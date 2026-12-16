"""Pruned prefill on a tiny random Qwen2.5-VL (CPU): exactness, shapes and positions."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("torchvision")
pytest.importorskip("transformers")
torch = pytest.importorskip("torch")

from foveate.data import load_samples  # noqa: E402
from foveate.data.frames import FrameStore  # noqa: E402


@pytest.fixture
def tiny(tmp_env):
    from foveate.backends.hf_backend import HFBackend
    from foveate.prune import PrunedPrefill

    import tiny_qwen

    model, proc = tiny_qwen.build()
    b = HFBackend("tiny", model=model, processor=proc, device="cpu", dtype="float32")
    return b, PrunedPrefill(b, impl="torch")


def test_keep_all_reproduces_the_model(tiny):
    b, pp = tiny
    from foveate.prune import Variant

    s = load_samples("synthetic", "full")[0]
    fb = FrameStore(None).load(s, 8, 224)
    enc = pp.encode(s, fb)
    assert enc.video_tokens == enc.grid[0] * enc.grid[1] * enc.grid[2]
    logits, info = pp.prefill(enc, Variant())
    with torch.inference_mode():
        full = b.model(**b.build_inputs(s, fb)).logits[0, -1]
    assert torch.allclose(logits, full, atol=1e-4)
    assert info["llm_tokens"] == enc.prompt_tokens and info["kept_video_tokens"] == enc.video_tokens


def test_pruned_variants_shrink_and_gather_positions(tiny):
    _, pp = tiny
    from foveate.prune import Variant

    s = load_samples("synthetic", "full")[0]
    enc = pp.encode(s, FrameStore(None).load(s, 8, 224))
    n, hw = enc.video_tokens, enc.grid[1] * enc.grid[2]
    for spec in ["temporal@0.5", "random@0.5", "temporal@0.25", "temporal-thr@0.5"]:
        v = Variant.parse(spec)
        keep = pp.keep_indices(enc, v, seed_key=s.qid)
        assert keep.tolist() == sorted(set(keep.tolist()))
        if v.method != "temporal-thr":
            assert keep.numel() == round(n * v.keep)
        if v.method.startswith("temporal"):
            assert set(range(hw)) <= set(keep.tolist())  # first time step always kept
        seq = pp._sequence(enc, keep)
        assert seq.numel() == enc.prompt_tokens - n + keep.numel()
        a = enc.video_span[0]
        assert torch.equal(enc.position_ids[:, :, seq][:, 0, a:a + keep.numel()],
                           enc.position_ids[:, 0, a + keep])
        logits, info = pp.prefill(enc, v, seed_key=s.qid)
        assert info["llm_tokens"] == seq.numel() and torch.isfinite(logits).all()
        row = pp.answer(s, logits)
        assert row["pred"] in "ABCD"
    # random is reproducible per question
    assert torch.equal(pp.keep_indices(enc, Variant.parse("random@0.5"), "q"),
                       pp.keep_indices(enc, Variant.parse("random@0.5"), "q"))


def test_variant_parse():
    from foveate.prune import Variant

    assert Variant.parse("none").name == "none"
    assert Variant.parse("temporal@0.5").keep == 0.5
    assert Variant.parse("temporal-thr@0.9").tau == 0.9
    with pytest.raises(ValueError):
        Variant.parse("bogus@1")


def test_prune_eval_and_summary(tiny, tmp_env):
    _, pp = tiny
    from foveate.prune import Variant
    from foveate.prune_eval import run_prune_bench, run_prune_eval, summarize_prune
    from foveate.utils import read_jsonl

    samples = load_samples("synthetic", "full")[:3]
    out = tmp_env / "pe.jsonl"
    vs = [Variant(), Variant.parse("temporal@0.5"), Variant.parse("random@0.5")]
    n = run_prune_eval(pp, samples, FrameStore(None), [(8, 224)], vs, [(4, 224)], out)
    assert n == 3 * 4
    assert run_prune_eval(pp, samples, FrameStore(None), [(8, 224)], vs, [(4, 224)], out) == 0
    summ = summarize_prune(list(read_jsonl(out)))
    by = {(r["config"], r["variant"]): r for r in summ}
    assert by[("8x224", "none")]["acc_diff"] == 0
    assert by[("8x224", "temporal@0.5")]["kept_fraction"] == pytest.approx(0.5)
    assert by[("4x224", "none")]["paired_n"] == 3
    rows = run_prune_bench(pp, samples[0], FrameStore(None), 8, 224, vs, warmup=0, repeats=2)
    assert [r["variant"] for r in rows] == ["none", "temporal@0.5", "random@0.5"]
    assert rows[1]["llm_tokens"] < rows[0]["llm_tokens"]


def _breakdown(tiny):
    b, pp = tiny
    from foveate.breakdown import (
        attention_sweep,
        dims_from_config,
        layer_breakdown,
        measured_for_roofline,
        profiler_table,
        roofline,
    )

    s = load_samples("synthetic", "full")[0]
    fb = FrameStore(None).load(s, 4, 224)
    rec = layer_breakdown(pp, s, fb, warmup=0, repeats=2)
    assert rec["llm.attn_calls"] == 2 and rec["llm.mlp_calls"] == 2  # 2 LLM layers
    assert rec["vision.attn_calls"] == 2 and rec["vision_ms"] > 0
    t, h, w = (int(v) for v in b.build_inputs(s, fb)["video_grid_thw"][0])
    rows = roofline(dims_from_config(b.model.config), int(rec["llm_tokens"]), (t, h, w),
                    65.0, 320.0, measured_for_roofline(rec))
    comp = {r["component"]: r for r in rows}
    assert comp["llm.mlp (gate, up, down)"]["bound"] in ("compute", "memory")
    assert "measured_ms" in comp["llm prefill total"]
    # The unfused attention core moves more bytes than the fused one, same FLOPs.
    f, u = comp["llm.attention core, fused kernel"], comp["llm.attention core, unfused (math/eager)"]
    assert f["gflop"] == u["gflop"] and u["mbytes"] > f["mbytes"]
    sweep = attention_sweep(pp, s, fb, modes=["sdpa", "eager", "sdpa:math"], warmup=0, repeats=1)
    assert [r["ok"] for r in sweep] == [True, True, True]
    assert getattr(b.model.config, "_attn_implementation", "sdpa") == "sdpa"  # restored
    top = profiler_table(pp, s, fb, top=5)
    assert len(top) == 5 and top[0]["self_cpu_ms"] >= top[-1]["self_cpu_ms"]
    return {"model": "tiny", "frames": 4, "res": 224, "gpu": None, "layer_breakdown": rec,
            "roofline": rows, "roofline_gpu": {"peak_tflops": 65.0, "mem_bw_gbs": 320.0},
            "attention_sweep": sweep + [{"attn": "sdpa:flash", "ok": False, "error": "x"}],
            "profiler_top": top}


def test_breakdown_and_roofline(tiny):
    out = _breakdown(tiny)
    assert out["layer_breakdown"]["repeats"] == 2


def test_kernels_report(tiny, tmp_env):
    import json

    from foveate.kernels_report import build_kernels_report
    from foveate.prune import Variant
    from foveate.prune_eval import run_prune_bench, run_prune_eval, summarize_prune
    from foveate.utils import read_jsonl

    _, pp = tiny
    kd = tmp_env / "results" / "kernels"
    kd.mkdir(parents=True)
    (kd / "breakdown_tiny.json").write_text(json.dumps(_breakdown(tiny), default=str))
    samples = load_samples("synthetic", "full")[:2]
    vs = [Variant(), Variant.parse("temporal@0.5"), Variant.parse("temporal-thr@0.9")]
    run_prune_eval(pp, samples, FrameStore(None), [(8, 224)], vs, [(4, 224)], kd / "e.jsonl")
    summ = summarize_prune(list(read_jsonl(kd / "e.jsonl")))
    (kd / "prune_eval_tiny.summary.json").write_text(json.dumps(summ))
    bench = run_prune_bench(pp, samples[0], FrameStore(None), 8, 224, vs, warmup=0, repeats=1)
    (kd / "prune_bench_tiny.json").write_text(json.dumps({"frames": 8, "res": 224, "impl": "torch",
                                                          "prefill": bench}))
    md = build_kernels_report(tmp_env / "results")
    assert "Prefill breakdown" in md and "Accuracy vs visual tokens" in md
    assert "Prefill latency per pruning variant" in md
    assert (kd / "figures" / "breakdown_tiny.png").exists()
    assert (kd / "figures" / "prune_eval_tiny.png").exists()


TRITON_PRUNE = textwrap.dedent('''
    import sys, torch
    sys.path.insert(0, sys.argv[1])
    import tiny_qwen
    from foveate.backends.hf_backend import HFBackend
    from foveate.data import load_samples
    from foveate.data.frames import FrameStore
    from foveate.prune import PrunedPrefill, Variant
    model, proc = tiny_qwen.build()
    b = HFBackend("tiny", model=model, processor=proc, device="cpu", dtype="float32")
    s = load_samples("synthetic", "full")[0]
    fb = FrameStore(None).load(s, 8, 224)
    pt, pr = PrunedPrefill(b, impl="triton"), PrunedPrefill(b, impl="torch")
    assert pt.impl == "triton"
    enc = pt.encode(s, fb)
    for spec in ["temporal@0.5", "temporal-thr@0.5", "random@0.25"]:
        v = Variant.parse(spec)
        assert torch.equal(pt.keep_indices(enc, v, "q"), pr.keep_indices(enc, v, "q")), spec
        a, b2 = pt.prefill(enc, v, "q")[0], pr.prefill(enc, v, "q")[0]
        assert torch.allclose(a, b2, atol=1e-5), spec
    print("TRITON_PRUNE_OK")
''')


def test_triton_path_matches_torch_path(tmp_env):
    pytest.importorskip("triton")
    here = Path(__file__).resolve().parent
    env = dict(os.environ, TRITON_INTERPRET="1")
    env["PYTHONPATH"] = str(here.parent / "src") + os.pathsep + env.get("PYTHONPATH", "")
    r = subprocess.run([sys.executable, "-c", TRITON_PRUNE, str(here)], env=env,
                       capture_output=True, text=True, timeout=900)
    assert "TRITON_PRUNE_OK" in r.stdout, r.stderr[-3000:]


def test_batched_vision_attention_matches_loop(tiny):
    b, pp = tiny
    from foveate import vision_attn

    s = load_samples("synthetic", "full")[0]
    for n, res in [(8, 224), (5, 448)]:
        rows = vision_attn.compare(pp, s, FrameStore(None).load(s, n, res), warmup=0, repeats=1)
        assert rows[1]["max_abs_diff_vs_loop"] < 1e-5
    assert vision_attn.enable(b.model) == 2  # tiny ViT has 2 blocks
    vision_attn.disable(b.model)
    assert not any(hasattr(m, "_fv_orig") for m in b.model.modules())


def test_llm_attention_repeat_kv_same_logits_no_gqa(tiny):
    _, pp = tiny
    import transformers.integrations.sdpa_attention as sa

    from foveate import llm_attn
    from foveate.prune import Variant

    s = load_samples("synthetic", "full")[0]
    enc = pp.encode(s, FrameStore(None).load(s, 8, 224))
    seen = []
    real = sa.torch.nn.functional.scaled_dot_product_attention

    def spy(*a, **k):
        seen.append(bool(k.get("enable_gqa", False)))
        return real(*a, **k)

    sa.torch.nn.functional.scaled_dot_product_attention = spy
    try:
        base, _ = pp.prefill(enc, Variant())
        assert any(seen)  # stock path asks SDPA for GQA (math kernel on a T4)
        seen.clear()
        with llm_attn.repeat_kv():
            fixed, _ = pp.prefill(enc, Variant())
        assert seen and not any(seen)
    finally:
        sa.torch.nn.functional.scaled_dot_product_attention = real
    assert torch.allclose(base, fixed, atol=1e-5)
    assert not llm_attn._STATE  # restored
