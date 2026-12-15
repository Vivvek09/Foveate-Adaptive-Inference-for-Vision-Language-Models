"""Does pruning visual tokens before prefill save time without losing accuracy?

`run_prune_eval`: every question, every pruning variant, one vision encode per question
(variants share it). Equal-token baselines run the *unpruned* model on fewer frames or a
lower resolution, so pruning is compared with the obvious cheaper alternative at the
same number of visual tokens, not only with the full input. Rows are appended to a
JSONL file and finished (question, config, variant) triples are skipped on restart.

`run_prune_bench`: latency only, on one question, with warm-up and repeated runs per
variant (median and min/max), so timing is not mixed with evaluation noise.

`kernel_microbench`: the scorer + gather step alone, eager PyTorch vs torch.compile vs
the Triton kernels, at the real shape (e.g. 4,464 tokens x 2,048 hidden, fp16).

`summarize_prune`: accuracy with bootstrap intervals, accuracy change vs the unpruned
run on the *same* questions (paired bootstrap), kept tokens and median prefill time.
"""

from __future__ import annotations

import logging
import math
import statistics
import time
from pathlib import Path

from .data import Sample
from .data.frames import FrameStore
from .prune import PrunedPrefill, Variant
from .utils import read_jsonl, write_jsonl

log = logging.getLogger(__name__)


def _done(path: Path) -> set[tuple]:
    if not path.exists():
        return set()
    return {(r["qid"], r["config"], r["variant"]) for r in read_jsonl(path) if "error" not in r}


def run_prune_eval(pp: PrunedPrefill, samples: list[Sample], store: FrameStore,
                   configs: list[tuple[int, int]], variants: list[Variant],
                   baselines: list[tuple[int, int]], out_path: Path,
                   extra: dict | None = None) -> int:
    """configs get every variant; baselines (frames, res) get only the unpruned run."""
    done = _done(out_path)
    plan = [((n, r), variants) for n, r in configs] + [((n, r), [Variant()]) for n, r in baselines]
    written = 0
    for i, s in enumerate(samples):
        for (n, res), vs in plan:
            cfg = f"{n}x{res}"
            todo = [v for v in vs if (s.qid, cfg, v.name) not in done]
            if not todo:
                continue
            rows = []
            try:
                fb = store.load(s, n, res, with_stats=False)
                enc = pp.encode(s, fb)
                for v in todo:
                    logits, info = pp.prefill(enc, v, seed_key=s.qid)
                    rows.append({"qid": s.qid, "task": s.task, "answer": s.answer, "config": cfg,
                                 "frames": n, "res": res, "vision_ms": enc.vision_ms,
                                 **info, **pp.answer(s, logits), **(extra or {})})
            except RuntimeError as e:  # most likely CUDA OOM; record it and move on
                log.warning("%s %s failed: %s", s.qid, cfg, str(e).splitlines()[0][:200])
                rows.append({"qid": s.qid, "config": cfg, "variant": "*", "error": str(e)[:300]})
                _free(pp)
            write_jsonl(out_path, rows, append=True)
            written += len(rows)
        if (i + 1) % 10 == 0:
            log.info("%d/%d questions", i + 1, len(samples))
    return written


def run_prune_bench(pp: PrunedPrefill, s: Sample, store: FrameStore, n: int, res: int,
                    variants: list[Variant], warmup: int = 2, repeats: int = 5) -> list[dict]:
    """Median prefill time per variant on one question (one shared vision encode)."""
    fb = store.load(s, n, res, with_stats=False)
    enc = pp.encode(s, fb)
    for _ in range(warmup):
        pp.encode(s, fb)
    vision = [pp.encode(s, fb).vision_ms for _ in range(repeats)]
    rows = []
    for v in variants:
        for _ in range(warmup):
            pp.prefill(enc, v, seed_key=s.qid)
        runs = [pp.prefill(enc, v, seed_key=s.qid)[1] for _ in range(repeats)]
        pre = sorted(r["prefill_ms"] for r in runs)
        prn = sorted(r["prune_ms"] for r in runs)
        rows.append({
            "variant": v.name, "frames": n, "res": res, "impl": pp.impl,
            "video_tokens": enc.video_tokens, "kept_video_tokens": runs[0]["kept_video_tokens"],
            "llm_tokens": runs[0]["llm_tokens"],
            "prefill_ms": statistics.median(pre), "prefill_min_ms": pre[0], "prefill_max_ms": pre[-1],
            "prune_ms": statistics.median(prn), "vision_ms": statistics.median(vision),
            "repeats": repeats,
        })
        log.info("%-18s kept %5d/%d tokens  prefill %.1f ms (prune %.2f ms)", v.name,
                 rows[-1]["kept_video_tokens"], enc.video_tokens, rows[-1]["prefill_ms"],
                 rows[-1]["prune_ms"])
    base = next((r for r in rows if r["variant"] == "none"), None)
    for r in rows:
        if base:
            r["prefill_saving"] = 1 - r["prefill_ms"] / base["prefill_ms"]
            e2e, e2e0 = r["vision_ms"] + r["prune_ms"] + r["prefill_ms"], base["vision_ms"] + base["prefill_ms"]
            r["vision_plus_prefill_saving"] = 1 - e2e / e2e0
    return rows


def _time_cuda(torch, fn, warmup: int, repeats: int) -> list[float]:
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(repeats):
        if torch.cuda.is_available():
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            fn()
            b.record()
            torch.cuda.synchronize()
            out.append(a.elapsed_time(b))
        else:
            t = time.perf_counter()
            fn()
            out.append((time.perf_counter() - t) * 1e3)
    return out


def kernel_microbench(n: int = 4464, d: int = 2048, hw: int = 558, keep: float = 0.5,
                      text: int = 120, dtype: str = "float16", device: str = "cuda",
                      warmup: int = 10, repeats: int = 50, impls=("eager", "compile", "triton")
                      ) -> list[dict]:
    """Score + select + gather (the whole pruning step) at a real shape, per implementation.

    Bytes moved are reported so achieved bandwidth can be compared with the GPU's peak:
    the step reads every visual token twice (itself and its predecessor) and writes the
    kept rows, so it is memory-bound by construction.
    """
    import torch

    from .kernels import reference as ref
    from .kernels import triton_prune as tp

    dt = getattr(torch, dtype)
    x = torch.randn(text + n + text, d, device=device, dtype=dt)
    k = round(n * keep)
    a, b = text, text + n

    def step(score_fn, gather_fn):
        def run():
            sc = score_fn(x[a:b], hw)
            kv = ref.select_keep(sc, keep_ratio=keep)
            seq = torch.cat([torch.arange(a, device=device), kv + a,
                             torch.arange(b, x.shape[0], device=device)])
            return gather_fn(x, seq)
        return run

    fns = {}
    if "eager" in impls:
        fns["eager"] = step(ref.temporal_scores, ref.gather_rows)
    if "compile" in impls:
        try:
            cs = torch.compile(ref.temporal_scores, dynamic=False)
            fns["compile"] = step(cs, ref.gather_rows)
        except Exception as e:  # noqa: BLE001
            log.warning("torch.compile unavailable: %s", e)
    if "triton" in impls and tp.available(x.device):
        fns["triton"] = step(lambda t, h: tp.temporal_scores(t.contiguous(), h), tp.gather_rows)
    eb = x.element_size()
    bytes_moved = eb * d * (2 * (n - hw) + 2 * (k + 2 * text))  # read pairs + read/write kept rows
    rows = []
    ref_out = None
    for name, fn in fns.items():
        try:
            out = fn()
            if ref_out is None:
                ref_out = out
            same = bool(torch.equal(out, ref_out))
            ms = _time_cuda(torch, fn, warmup, repeats)
        except Exception as e:  # noqa: BLE001 - e.g. inductor needs a compiler toolchain
            rows.append({"impl": name, "error": f"{type(e).__name__}: {str(e)[:200]}"})
            continue
        med = statistics.median(ms)
        rows.append({"impl": name, "n": n, "d": d, "hw": hw, "keep": keep, "dtype": dtype,
                     "median_ms": med, "min_ms": min(ms), "max_ms": max(ms), "repeats": repeats,
                     "gbytes_per_s": bytes_moved / (med / 1e3) / 1e9, "matches_eager": same})
    # Score kernel alone: the part Triton fuses.
    xs = x[a:b].contiguous()
    scorers = {"eager": ref.temporal_scores}
    if tp.available(x.device):
        scorers["triton"] = tp.temporal_scores
    for name, sf in scorers.items():
        ms = _time_cuda(torch, lambda sf=sf: sf(xs, hw), warmup, repeats)
        med = statistics.median(ms)
        rows.append({"impl": f"{name} (score only)", "n": n, "d": d, "median_ms": med,
                     "min_ms": min(ms), "max_ms": max(ms), "repeats": repeats,
                     "gbytes_per_s": eb * d * 2 * (n - hw) / (med / 1e3) / 1e9})
    return rows


def summarize_prune(rows: list[dict], ref_config: str | None = None) -> list[dict]:
    """Accuracy (bootstrap CI), paired change vs unpruned on the same questions, cost."""
    import pandas as pd

    from .stats import bootstrap_ci, paired_bootstrap_diff

    df = pd.DataFrame([r for r in rows if "error" not in r])
    if df.empty:
        return []
    if ref_config is None:
        ref_config = df.loc[df["video_tokens"].idxmax(), "config"]
    base = df[(df["config"] == ref_config) & (df["variant"] == "none")].set_index("qid")
    out = []
    for (cfg, var), g in df.groupby(["config", "variant"], sort=False):
        acc, lo, hi = bootstrap_ci(g["correct"].astype(float).to_numpy())
        rec = {"config": cfg, "variant": var, "n": int(len(g)), "accuracy": acc, "acc_lo": lo,
               "acc_hi": hi, "video_tokens": float(g["kept_video_tokens"].mean()),
               "kept_fraction": float((g["kept_video_tokens"] / g["video_tokens"]).mean()),
               "llm_tokens": float(g["llm_tokens"].mean()),
               "prefill_ms": float(g["prefill_ms"].median()),
               "vision_ms": float(g["vision_ms"].median()),
               "prune_ms": float(g["prune_ms"].median())}
        common = g.set_index("qid").index.intersection(base.index)
        if len(common) and not base.empty:
            a = g.set_index("qid").loc[common, "correct"].astype(float).to_numpy()
            b = base.loc[common, "correct"].astype(float).to_numpy()
            d, dlo, dhi = paired_bootstrap_diff(a, b)
            rec.update(acc_diff=d, acc_diff_lo=dlo, acc_diff_hi=dhi, paired_n=int(len(common)))
            rec["prefill_saving"] = 1 - rec["prefill_ms"] / float(base["prefill_ms"].median())
        out.append(rec)
    out.sort(key=lambda r: (-r["video_tokens"], r["variant"]))
    return out


def _free(pp):
    import gc

    gc.collect()
    if pp.b._cuda:
        pp.torch.cuda.empty_cache()


def parse_configs(specs: list[str]) -> list[tuple[int, int]]:
    out = []
    for s in specs or []:
        n, _, r = s.lower().partition("x")
        out.append((int(n), int(r)))
    return out


def fmt_pct(x: float) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.1f}%"
