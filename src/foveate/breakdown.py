"""Where does prefill GPU time go? Per-component timing, attention backends and a roofline.

Three measurements on one question at one setting (default 16 frames x 672 px):

1. `layer_breakdown`: forward hooks on every vision block and every LLM layer split GPU
   time into vision attention / vision MLP / vision other and LLM attention / LLM MLP /
   LLM other (norms, residuals, embedding, lm_head, Python gaps). Each hook records a CUDA
   event *and* a CPU timestamp. When the GPU time of a component is close to its CPU time
   and much larger than the summed kernel time from the profiler, that component is
   launch-bound (the GPU waits for Python), not compute- or memory-bound.
2. `attention_sweep`: the same prefill with every attention implementation this GPU can
   run (eager, and SDPA restricted to its math / memory-efficient / flash kernels).
3. `roofline`: analytic FLOPs and bytes per component from the model config, the
   arithmetic intensity of each, and the floor time on this GPU. Compared with the
   measured times this says which components are compute-bound, which are memory-bound,
   and how far each is from its floor.

`profiler_table` adds the torch.profiler kernel table and a Chrome trace (open it in
Perfetto). NVTX ranges are pushed per component when `nvtx=True`, so an Nsight Systems
capture (`nsys profile -t cuda,nvtx ...`) shows the same split on its timeline.

Nothing here assumes a GPU: on CPU (tests) CUDA events fall back to wall time and the
GPU-specific fields are left empty.
"""

from __future__ import annotations

import contextlib
import logging
import re
import shutil
import statistics
import subprocess
import time

log = logging.getLogger(__name__)

VISION_BLOCK = re.compile(r"(?:^|\.)visual\.blocks\.\d+\.(attn|mlp)$")
LLM_LAYER = re.compile(r"(?:^|\.)layers\.\d+\.(self_attn|mlp)$")


# -- 1. per-component timing --------------------------------------------------------


class ModuleTimer:
    """Forward pre/post hooks that time named modules into categories.

    Records a CUDA event on the current stream at each boundary (GPU time between two
    points of the stream) and `time.perf_counter()` (CPU time spent issuing the work).
    """

    def __init__(self, model, cuda: bool, nvtx: bool = False):
        import torch

        self.torch = torch
        self.cuda = cuda
        self.nvtx = nvtx and cuda
        self.handles = []
        self.open: dict[int, tuple] = {}
        self.spans: list[tuple[str, object, object, float, float]] = []
        for name, mod in model.named_modules():
            cat = self.category(name)
            if cat:
                self.handles.append(mod.register_forward_pre_hook(self._pre(cat)))
                self.handles.append(mod.register_forward_hook(self._post(cat)))

    @staticmethod
    def category(name: str) -> str | None:
        m = VISION_BLOCK.search(name)
        if m:
            return "vision." + m.group(1)
        m = LLM_LAYER.search(name)
        if m:
            return "llm." + ("attn" if m.group(1) == "self_attn" else "mlp")
        return None

    def _stamp(self):
        if self.cuda:
            e = self.torch.cuda.Event(enable_timing=True)
            e.record()
            return e
        return None

    def _pre(self, cat):
        def hook(mod, args):
            if self.nvtx:
                self.torch.cuda.nvtx.range_push(cat)
            self.open[id(mod)] = (self._stamp(), time.perf_counter())
        return hook

    def _post(self, cat):
        def hook(mod, args, out):
            e0, c0 = self.open.pop(id(mod))
            self.spans.append((cat, e0, self._stamp(), c0, time.perf_counter()))
            if self.nvtx:
                self.torch.cuda.nvtx.range_pop()
        return hook

    def reset(self):
        self.spans.clear()
        self.open.clear()

    def totals(self) -> dict[str, dict[str, float]]:
        """{category: {"gpu_ms", "cpu_ms", "calls"}}; call after synchronizing."""
        out: dict[str, dict[str, float]] = {}
        for cat, e0, e1, c0, c1 in self.spans:
            d = out.setdefault(cat, {"gpu_ms": 0.0, "cpu_ms": 0.0, "calls": 0})
            d["gpu_ms"] += e0.elapsed_time(e1) if e0 is not None else (c1 - c0) * 1e3
            d["cpu_ms"] += (c1 - c0) * 1e3
            d["calls"] += 1
        return out

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()


def _one_pass(pp, s, fb, timer: ModuleTimer | None):
    """encode + unpruned prefill; returns the flat timing record of this pass."""
    from .prune import Variant

    if timer:
        timer.reset()
    nvtx = timer is not None and timer.nvtx
    if nvtx:
        pp.torch.cuda.nvtx.range_push("encode")
    c0 = time.perf_counter()
    enc = pp.encode(s, fb)
    c1 = time.perf_counter()
    if nvtx:
        pp.torch.cuda.nvtx.range_pop()
        pp.torch.cuda.nvtx.range_push("prefill")
    _, info = pp.prefill(enc, Variant())
    c2 = time.perf_counter()
    if nvtx:
        pp.torch.cuda.nvtx.range_pop()
    rec = {
        "video_tokens": enc.video_tokens, "llm_tokens": info["llm_tokens"],
        "grid": list(enc.grid), "preprocess_ms": enc.preprocess_ms, "h2d_ms": enc.h2d_ms,
        "vision_ms": enc.vision_ms, "prefill_ms": info["prefill_ms"],
        "encode_wall_ms": (c1 - c0) * 1e3, "prefill_wall_ms": (c2 - c1) * 1e3,
    }
    if timer:
        tot = timer.totals()
        for cat, d in tot.items():
            rec[f"{cat}_gpu_ms"] = d["gpu_ms"]
            rec[f"{cat}_cpu_ms"] = d["cpu_ms"]
            rec[f"{cat}_calls"] = d["calls"]
        for side, total in (("vision", rec["vision_ms"]), ("llm", rec["prefill_ms"])):
            inner = sum(tot.get(f"{side}.{k}", {}).get("gpu_ms", 0.0) for k in ("attn", "mlp"))
            rec[f"{side}.other_gpu_ms"] = max(total - inner, 0.0)
    return rec


def _median_record(recs: list[dict]) -> dict:
    out = {}
    for k, v in recs[0].items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out[k] = float(statistics.median(r[k] for r in recs if k in r))
            if len(recs) > 1 and k.endswith("_ms"):
                vals = sorted(r[k] for r in recs if k in r)
                out[k.replace("_ms", "_min_ms")] = float(vals[0])
                out[k.replace("_ms", "_max_ms")] = float(vals[-1])
        else:
            out[k] = v
    out["repeats"] = len(recs)
    return out


def layer_breakdown(pp, s, fb, warmup: int = 1, repeats: int = 3, nvtx: bool = False) -> dict:
    """Median per-component GPU/CPU time over `repeats` passes (after `warmup`)."""
    timer = ModuleTimer(pp.model, cuda=pp.b._cuda, nvtx=nvtx)
    try:
        for _ in range(warmup):
            _one_pass(pp, s, fb, timer)
        recs = [_one_pass(pp, s, fb, timer) for _ in range(repeats)]
    finally:
        timer.remove()
    return _median_record(recs)


# -- 2. attention implementations ---------------------------------------------------

ATTN_MODES = ("sdpa", "sdpa:math", "sdpa:efficient", "sdpa:flash", "eager")


def _set_attn(model, impl: str) -> None:
    """Switch eager <-> sdpa on a loaded model (Transformers API differs by version)."""
    if hasattr(model, "set_attn_implementation"):
        model.set_attn_implementation(impl)
        return
    for m in model.modules():  # older versions: flip every sub-config
        cfg = getattr(m, "config", None)
        if cfg is not None and hasattr(cfg, "_attn_implementation"):
            cfg._attn_implementation = impl


@contextlib.contextmanager
def attention_mode(model, mode: str):
    """'eager', 'sdpa' (PyTorch picks), or 'sdpa:<math|efficient|flash|cudnn>'."""
    impl, _, kernel = mode.partition(":")
    before = getattr(model.config, "_attn_implementation", "sdpa")
    _set_attn(model, impl)
    try:
        if kernel:
            from torch.nn.attention import SDPBackend, sdpa_kernel

            backend = {"math": SDPBackend.MATH, "efficient": SDPBackend.EFFICIENT_ATTENTION,
                       "flash": SDPBackend.FLASH_ATTENTION,
                       "cudnn": SDPBackend.CUDNN_ATTENTION}[kernel]
            with sdpa_kernel([backend]):
                yield
        else:
            yield
    finally:
        _set_attn(model, before)


def attention_sweep(pp, s, fb, modes=ATTN_MODES, warmup: int = 1, repeats: int = 3) -> list[dict]:
    """Vision and prefill time under each attention implementation; failures are rows too."""
    rows = []
    for mode in modes:
        try:
            with attention_mode(pp.model, mode):
                for _ in range(warmup):
                    _one_pass(pp, s, fb, None)
                recs = [_one_pass(pp, s, fb, None) for _ in range(repeats)]
            rows.append({"attn": mode, "ok": True, **_median_record(recs),
                         "peak_mem_gb": _peak_gb(pp)})
        except Exception as e:  # noqa: BLE001 - e.g. flash kernels do not exist on sm75
            msg = str(e).strip().splitlines()[0][:240] if str(e).strip() else type(e).__name__
            log.warning("attention mode %s failed: %s", mode, msg)
            rows.append({"attn": mode, "ok": False, "error": f"{type(e).__name__}: {msg}"})
            _free(pp)
        log.info("attn %-15s %s", mode, _fmt(rows[-1]))
    return rows


def _fmt(r: dict) -> str:
    if not r.get("ok"):
        return r.get("error", "")
    return f"vision {r['vision_ms']:.0f} ms, prefill {r['prefill_ms']:.0f} ms"


def _peak_gb(pp) -> float | None:
    if not pp.b._cuda:
        return None
    gb = pp.torch.cuda.max_memory_allocated() / 2**30
    pp.torch.cuda.reset_peak_memory_stats()
    return gb


def _free(pp):
    import gc

    gc.collect()
    if pp.b._cuda:
        pp.torch.cuda.empty_cache()


# -- 3. roofline --------------------------------------------------------------------


def dims_from_config(config) -> dict:
    """The shapes the cost model needs, read from a Qwen2.5-VL config object."""
    t = getattr(config, "text_config", config)
    v = config.vision_config
    heads = t.num_attention_heads
    head_dim = getattr(t, "head_dim", None) or t.hidden_size // heads
    return {
        "llm_layers": t.num_hidden_layers, "hidden": t.hidden_size,
        "intermediate": t.intermediate_size, "heads": heads,
        "kv_heads": t.num_key_value_heads, "head_dim": head_dim, "vocab": t.vocab_size,
        "vit_layers": v.depth, "vit_hidden": v.hidden_size,
        "vit_intermediate": v.intermediate_size, "vit_heads": v.num_heads,
        "vit_full_layers": len(getattr(v, "fullatt_block_indexes", []) or []),
        "vit_window_patches": (v.window_size // v.patch_size) ** 2,
        "merge": v.spatial_merge_size, "vit_out": getattr(v, "out_hidden_size", t.hidden_size),
    }


def _row(component, flops, bytes_, peak_tflops, bw_gbs, measured_ms=None, note=""):
    r = {"component": component, "gflop": flops / 1e9, "mbytes": bytes_ / 1e6,
         "intensity": flops / bytes_ if bytes_ else float("inf"), "note": note}
    if peak_tflops and bw_gbs:
        ridge = peak_tflops * 1e12 / (bw_gbs * 1e9)
        compute_ms = flops / (peak_tflops * 1e12) * 1e3
        memory_ms = bytes_ / (bw_gbs * 1e9) * 1e3
        r.update(ridge=ridge, bound="compute" if r["intensity"] >= ridge else "memory",
                 floor_ms=max(compute_ms, memory_ms))
        if measured_ms:
            r["measured_ms"] = measured_ms
            r["achieved_tflops"] = flops / (measured_ms / 1e3) / 1e12
            r["pct_of_peak"] = 100 * r["achieved_tflops"] / peak_tflops
            r["x_over_floor"] = measured_ms / r["floor_ms"]
    return r


def roofline(dims: dict, llm_tokens: int, grid_thw: tuple[int, int, int],
             peak_tflops: float | None, bw_gbs: float | None, measured: dict | None = None,
             bytes_per: int = 2) -> list[dict]:
    """FLOPs, bytes, arithmetic intensity and floor time per prefill component.

    grid_thw is the vision grid in *patches* (t temporal slices of h x w patches), as in
    `video_grid_thw`. Byte counts are the minimum traffic of each operation (weights once,
    activations in and out once), so measured/floor is a lower bound on the inefficiency.
    `measured` maps component -> measured ms (from `layer_breakdown`).
    """
    m = measured or {}
    B = bytes_per
    L = llm_tokens
    d = dims
    h, inter, nl = d["hidden"], d["intermediate"], d["llm_layers"]
    q, kv = d["heads"] * d["head_dim"], d["kv_heads"] * d["head_dim"]
    t, gh, gw = grid_thw
    P = t * gh * gw  # vision patches
    per_slice = gh * gw
    vh, vi, vl = d["vit_hidden"], d["vit_intermediate"], d["vit_layers"]
    full, win = d["vit_full_layers"], d["vit_window_patches"]

    rows = []
    # Vision encoder: qkv + proj GEMMs and attention cores (window and full), gated MLP.
    p_attn = 4 * vh * vh
    p_mlp = 3 * vh * vi
    f_vattn_lin = 2 * P * p_attn * vl
    b_vattn_lin = B * vl * (p_attn + P * (vh + 3 * vh + vh + vh))
    # Window layers: each patch attends to `win` patches; full layers: to its whole slice.
    f_vcore = 4 * vh * P * (win * (vl - full) + per_slice * full)
    b_vcore = B * 4 * P * vh * vl  # q, k, v, o once each (fused kernel)
    f_vmlp = 2 * P * p_mlp * vl
    b_vmlp = B * vl * (p_mlp + P * (vh + 3 * vi + vh))
    rows.append(_row("vision.attention core only", f_vcore, b_vcore, peak_tflops, bw_gbs,
                     note=f"{vl - full} window layers ({win} patches), {full} full layers "
                          f"({per_slice} patches per slice)"))
    rows.append(_row("vision.attn (qkv, proj + core)", f_vattn_lin + f_vcore,
                     b_vattn_lin + b_vcore, peak_tflops, bw_gbs, m.get("vision.attn"),
                     note=f"{vl} blocks x {P} patches"))
    rows.append(_row("vision.mlp (gate, up, down)", f_vmlp, b_vmlp, peak_tflops, bw_gbs,
                     m.get("vision.mlp")))
    rows.append(_row("vision total", f_vattn_lin + f_vcore + f_vmlp,
                     b_vattn_lin + b_vcore + b_vmlp, peak_tflops, bw_gbs, m.get("vision")))

    # LLM prefill: projections, gated MLP, causal attention core, lm_head on one token.
    p_qkvo = h * (q + 2 * kv) + q * h
    p_mlp = 3 * h * inter
    f_qkvo = 2 * L * p_qkvo * nl
    b_qkvo = B * nl * (p_qkvo + L * (h + q + 2 * kv + q + h))
    f_mlp = 2 * L * p_mlp * nl
    b_mlp = B * nl * (p_mlp + L * (h + 3 * inter + h))
    f_core = 2 * d["heads"] * d["head_dim"] * L * L * nl  # QK^T + PV, causal half
    b_core_fused = B * nl * L * (q + 2 * kv + q)
    # Unfused (eager / math): K, V repeated to every head, scores and probs round-trip HBM.
    b_core_math = b_core_fused + B * nl * (2 * L * q + 4 * d["heads"] * L * L)
    rows.append(_row("llm.attention projections (q, k, v, o)", f_qkvo, b_qkvo, peak_tflops, bw_gbs))
    rows.append(_row("llm.attention core, fused kernel", f_core, b_core_fused, peak_tflops, bw_gbs,
                     note="flash / memory-efficient: scores never leave SRAM"))
    rows.append(_row("llm.attention core, unfused (math/eager)", f_core, b_core_math,
                     peak_tflops, bw_gbs, note="scores + probs written and read in HBM"))
    rows.append(_row("llm.attn (projections + fused core)", f_qkvo + f_core, b_qkvo + b_core_fused,
                     peak_tflops, bw_gbs, m.get("llm.attn")))
    rows.append(_row("llm.mlp (gate, up, down)", f_mlp, b_mlp, peak_tflops, bw_gbs, m.get("llm.mlp")))
    f_tot = f_qkvo + f_core + f_mlp + 2 * h * d["vocab"]
    b_tot = b_qkvo + b_core_fused + b_mlp + B * h * d["vocab"]
    rows.append(_row("llm prefill total", f_tot, b_tot, peak_tflops, bw_gbs, m.get("llm")))
    return rows


def measured_for_roofline(rec: dict) -> dict:
    """Map a `layer_breakdown` record onto `roofline`'s component names."""
    out = {"vision": rec.get("vision_ms"), "llm": rec.get("prefill_ms")}
    for k in ("vision.attn", "vision.mlp", "llm.attn", "llm.mlp"):
        if f"{k}_gpu_ms" in rec:
            out[k] = rec[f"{k}_gpu_ms"]
    return {k: v for k, v in out.items() if v}


# -- profiler ------------------------------------------------------------------------


def profiler_table(pp, s, fb, trace_path=None, top: int = 25) -> list[dict]:
    """torch.profiler over one encode + prefill: top kernels by self device time."""
    from torch.profiler import ProfilerActivity, profile

    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if pp.b._cuda else [])
    _one_pass(pp, s, fb, None)  # warm
    with profile(activities=acts, record_shapes=False) as prof:
        _one_pass(pp, s, fb, None)
    if trace_path:
        prof.export_chrome_trace(str(trace_path))
    rows = []
    for ev in prof.key_averages():
        dev = getattr(ev, "self_device_time_total", None)
        if dev is None:
            dev = getattr(ev, "self_cuda_time_total", 0)
        rows.append({"name": ev.key[:120], "calls": ev.count, "self_device_ms": dev / 1e3,
                     "self_cpu_ms": ev.self_cpu_time_total / 1e3})
    key = "self_device_ms" if pp.b._cuda else "self_cpu_ms"
    rows.sort(key=lambda r: r[key], reverse=True)
    total = sum(r[key] for r in rows)
    for r in rows:
        r["pct"] = 100 * r[key] / total if total else 0.0
    return rows[:top]


# -- environment check ---------------------------------------------------------------


def gpu_check() -> dict:
    """What this machine can run: profilers, Triton codegen, SDPA kernels."""
    import torch

    out: dict = {"torch": torch.__version__, "cuda": torch.version.cuda,
                 "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                 "capability": list(torch.cuda.get_device_capability(0))
                 if torch.cuda.is_available() else None}
    for tool in ("nvidia-smi", "nsys", "ncu"):
        path = shutil.which(tool)
        out[tool] = path
        if path and tool != "nvidia-smi":
            try:
                v = subprocess.run([tool, "--version"], capture_output=True, text=True, timeout=30)
                out[f"{tool}_version"] = (v.stdout or v.stderr).strip().splitlines()[-1][:120]
            except Exception as e:  # noqa: BLE001
                out[f"{tool}_version"] = f"error: {e}"
    try:
        import triton

        out["triton"] = triton.__version__
    except ImportError:
        out["triton"] = None
    if not torch.cuda.is_available():
        return out
    out["triton_dot_fp16"] = _triton_dot_check()
    out["triton_prune_kernels"] = _prune_kernel_check()
    from torch.nn.attention import SDPBackend, sdpa_kernel

    q = torch.randn(1, 16, 1024, 128, device="cuda", dtype=torch.float16)
    sd = {}
    for name, be in [("math", SDPBackend.MATH), ("efficient", SDPBackend.EFFICIENT_ATTENTION),
                     ("flash", SDPBackend.FLASH_ATTENTION), ("cudnn", SDPBackend.CUDNN_ATTENTION)]:
        try:
            with sdpa_kernel([be]):
                torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)
            torch.cuda.synchronize()
            sd[name] = "ok"
        except Exception as e:  # noqa: BLE001
            sd[name] = f"{type(e).__name__}: {str(e).strip().splitlines()[0][:160] if str(e).strip() else ''}"
    out["sdpa_kernels"] = sd
    try:
        from .llm_attn import dispatch_check

        out["sdpa_gqa"] = dispatch_check()
    except Exception as e:  # noqa: BLE001
        out["sdpa_gqa"] = f"{type(e).__name__}: {str(e)[:160]}"
    return out


def _triton_dot_check() -> str:
    """Can Triton emit tensor-core fp16 matmuls on this GPU (tl.dot on sm75)?"""
    try:
        import torch
        import triton
        import triton.language as tl

        @triton.jit
        def k(A, B, C, N: tl.constexpr):
            r = tl.arange(0, N)
            a = tl.load(A + r[:, None] * N + r[None, :])
            b = tl.load(B + r[:, None] * N + r[None, :])
            tl.store(C + r[:, None] * N + r[None, :], tl.dot(a, b))

        a = torch.randn(32, 32, device="cuda", dtype=torch.float16)
        b = torch.randn(32, 32, device="cuda", dtype=torch.float16)
        c = torch.empty(32, 32, device="cuda", dtype=torch.float32)
        k[(1,)](a, b, c, N=32)
        err = (c - a.float() @ b.float()).abs().max().item()
        return f"ok (max err {err:.2e})"
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {str(e).strip().splitlines()[0][:160] if str(e).strip() else ''}"


def _prune_kernel_check() -> str:
    try:
        import torch

        from .kernels import reference as ref
        from .kernels import triton_prune as tp

        x = torch.randn(4464, 2048, device="cuda", dtype=torch.float16)
        err = (tp.temporal_scores(x, 558)[558:] - ref.temporal_scores(x, 558)[558:]).abs().max().item()
        idx = torch.arange(0, 4464, 3, device="cuda")
        same = torch.equal(tp.gather_rows(x, idx), x[idx])
        return f"ok (score max err {err:.2e}, gather exact={same})"
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {str(e).strip().splitlines()[0][:160] if str(e).strip() else ''}"
