"""Command-line entry point: `foveate <command> ...`.

Every command that touches data takes a mode:
    --smoke   8 questions x 1-2 configs: does the GPU stack work at all?
    --pilot   fixed-seed 30% stratified by task (the default)
    --full    everything, resumable across sessions
(also spelled --subset smoke|pilot|full). `foveate smoke` runs and checks the
smoke mode end to end and writes results/smoke/SMOKE.md.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

from . import config as C
from .utils import capture_env, setup_logging

log = logging.getLogger("foveate")


def _subset_args(p: argparse.ArgumentParser) -> None:
    g = p.add_mutually_exclusive_group()
    g.add_argument("--subset", choices=["smoke", "pilot", "full"], default="pilot",
                   help="smoke = 8 questions x 1-2 configs; pilot = fixed-seed 30%% stratified "
                        "subset (default); full = everything")
    g.add_argument("--smoke", dest="subset", action="store_const", const="smoke")
    g.add_argument("--pilot", dest="subset", action="store_const", const="pilot")
    g.add_argument("--full", dest="subset", action="store_const", const="full")
    p.add_argument("--tasks", default=None,
                   help="MVBench tasks: all (default), lite (skip the 11 GB perception zip), "
                        "or a comma list")
    p.add_argument("--limit", type=int, default=None, help="cap questions (smoke tests)")


def _samples(args, cfg):
    from .data import load_samples

    tasks = args.tasks.split(",") if args.tasks and "," in args.tasks else args.tasks
    return load_samples(args.dataset, args.subset, fraction=cfg["pilot_fraction"],
                        seed=cfg["seed"], tasks=tasks, limit=args.limit)


def _store_res(cfg, dataset: str) -> int:
    return max(C.VisualConfig.parse(s, m).res for m, specs in cfg["grid"][dataset].items() for s in specs)


# -- commands ----------------------------------------------------------------


def cmd_env(args, cfg):
    print(json.dumps(capture_env(), indent=1))


def cmd_download(args, cfg):
    root = C.data_root()
    if args.dataset == "mvbench":
        from .data import mvbench

        mvbench.download(root, args.tasks, keep_zips=args.keep_zips)
    elif args.dataset == "lingoqa":
        from .data import lingoqa

        lingoqa.download(root)
    elif args.dataset == "synthetic":
        from .data import synthetic

        synthetic.generate(root)
    log.info("data is under %s", root)


def cmd_profile(args, cfg):
    from .backends.hf_backend import HFBackend
    from .data import load_samples
    from .profile import run_profile, summarize

    pcfg = cfg["profile"]
    mid = C.model_id(cfg, args.model)
    samples = load_samples(args.source, "full", tasks=args.tasks, limit=1)
    backend = HFBackend(mid, dtype=args.dtype, attn_implementation=args.attn)
    out = C.results_root() / "profile" / f"{args.model}_{args.source}.jsonl"
    rows = run_profile(
        backend, mid, samples,
        frames=args.frames or pcfg["frames"], resolutions=args.res or pcfg["res"],
        out_tokens=args.out_tokens or pcfg["out_tokens"],
        decode_sweep=pcfg["decode_sweep_out_tokens"],
        warmup=args.warmup if args.warmup is not None else pcfg["warmup"],
        repeats=args.repeats or pcfg["repeats"], out_path=out,
        cache_dir=C.cache_root() / "profile",
    )
    summ = summarize(rows, mid, args.peak_tflops, args.mem_bw)
    out.with_suffix(".summary.json").write_text(json.dumps(summ, indent=1))
    log.info("wrote %s and %s", out, out.with_suffix(".summary.json"))


def _spawn_shards(args, n_gpus: int) -> None:
    """One child process per GPU, each running a deterministic shard of the questions."""
    argv = [a for a in sys.argv[1:]]
    if "--gpus" in argv:
        i = argv.index("--gpus")
        del argv[i:i + 2]
    procs = []
    for g in range(n_gpus):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
        cmd = [sys.executable, "-m", "foveate.cli", *argv, "--shard", str(g), "--num-shards", str(n_gpus)]
        log.info("GPU %d: %s", g, " ".join(cmd))
        procs.append(subprocess.Popen(cmd, env=env))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise SystemExit(f"shard processes exited with {codes}")


def cmd_grid(args, cfg):
    if args.gpus > 1 and args.shard is None:
        return _spawn_shards(args, args.gpus)
    from .grid import HFGridAdapter, run_dir, run_grid
    from .memory import check_fit, record_skip, record_skips
    from .utils import resolve_dtype

    samples = _samples(args, cfg)
    configs = ([C.VisualConfig.parse(s, args.model) for s in args.configs]
               if args.configs else C.grid_configs(cfg, args.dataset, args.model, args.subset))
    configs = [c for c in configs if c.model == args.model]
    mid = C.model_id(cfg, args.model)
    quant = C.model_quantization(cfg, args.model)
    rd = run_dir(args.dataset, args.subset)
    dtype = resolve_dtype(args.dtype)  # explicit: fp16 on T4, never a silent bf16
    if quant == "awq":
        dtype = "float16"
    corr_tag = ",".join(args.corruption) if args.corruption else None

    def fit(kind):
        checks = [check_fit(c, mid, backend=kind, dtype=dtype, max_model_len=args.max_model_len,
                            gpu_mem_util=args.gpu_mem) for c in configs]
        record_skips(rd, checks, {"corruption": corr_tag})
        return [c for c, k in zip(configs, checks) if k.ok]

    backend = None
    if args.backend in ("vllm", "auto"):
        ok = fit("vllm")
        if not ok:
            log.warning("no config fits on this GPU with vLLM; nothing to run")
            return
        try:
            from .backends.vllm_backend import VLLMBackend

            backend = VLLMBackend(
                mid, quantization=quant, dtype=dtype,
                max_res=max(c.res for c in ok), max_model_len=args.max_model_len,
                gpu_memory_utilization=args.gpu_mem, enforce_eager=args.enforce_eager,
                tensor_parallel_size=args.tp, max_num_seqs=args.max_num_seqs, seed=cfg["seed"],
            )
            configs = ok
        except Exception as e:  # noqa: BLE001 - any vLLM start-up failure
            if args.backend == "vllm":
                raise
            from .utils import root_cause

            msg = f"{type(e).__name__}: {str(e).splitlines()[0][:300] if str(e) else ''}"
            cause = root_cause(e)
            log.warning("vLLM unavailable (%s; root cause %s); falling back to the Transformers "
                        "backend. Its rows are labelled backend=hf: accuracy is comparable, "
                        "timings are not.", msg, cause, exc_info=True)
            _log_event(rd, {"event": "vllm_fallback_to_hf", "model": args.model, "error": msg,
                            "root_cause": cause, "shard": args.shard})
            _free_gpu()
    if backend is None:
        if quant:
            # The HF path here loads plain fp16 checkpoints only; never swap in another model.
            for c in configs:
                record_skip(rd, c.name, mid, "hf", dtype,
                            f"{quant} checkpoint needs vLLM; the Transformers fallback does not "
                            "load it on T4 in this project", corruption=corr_tag)
            return
        configs = fit("hf")
        if not configs:
            return
        from .backends.hf_backend import HFBackend

        backend = HFGridAdapter(HFBackend(mid, dtype=dtype, attn_implementation=args.attn))
    corruptions = args.corruption or [None]
    for corr in corruptions:
        run_grid(backend, samples, configs, dataset=args.dataset, subset=args.subset,
                 corruption=corr, shard_id=args.shard or 0, num_shards=args.num_shards,
                 batch_size=args.batch_size, probe=0 if corr else args.probe,
                 workers=args.workers, store_res=_store_res(cfg, args.dataset))


def _log_event(rd: Path, rec: dict) -> None:
    rd.mkdir(parents=True, exist_ok=True)
    with (rd / "events.jsonl").open("a") as f:
        f.write(json.dumps({"time": time.time(), **rec}) + "\n")


def _free_gpu():
    import gc

    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except ImportError:
        pass


def cmd_shift(args, cfg):
    """Re-run this model's shift configs on fog / night / blur copies."""
    sh = cfg["shift"]
    args.configs = [s for s in sh["configs"][args.dataset] if s.startswith(args.model + ":")]
    if not args.configs:
        log.info("no shift configs for model %s", args.model)
        return
    args.corruption = args.corruption or [f"{c}:{sh['severity']}" for c in sh["corruptions"]]
    return cmd_grid(args, cfg)


def cmd_judge(args, cfg):
    from .grid import run_dir
    from .judge import judge_dir

    samples = {s.qid: s for s in _samples(args, cfg)}
    judge_dir(run_dir(args.dataset, args.subset), samples, device=args.device)


def cmd_replay(args, cfg):
    from .drift import shift_report
    from .grid import run_dir
    from .policy import build_table, load_costs, load_rows, replay

    rd = run_dir(args.dataset, args.subset)
    df = load_rows(rd)
    costs = load_costs(rd)
    model_ids = {k: v["id"] for k, v in cfg["models"].items()}
    t = build_table(df, costs, cost_metric=args.cost, model_ids=model_ids)
    ladder = args.ladder or cfg["ladder"][args.dataset]
    rep = replay(t, ladder, ref=args.ref, tol=args.tol, seed=cfg["seed"])
    out = rd / "replay"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(rep, indent=1))
    policy = {"dataset": args.dataset, "ladder": rep["ladder"], "tau": rep["tau"],
              "rules": rep["rules"], "costs": rep["costs"], "cost_metric": rep["cost_metric"]}
    (out / "policy.json").write_text(json.dumps(policy, indent=1))
    if args.seeds > 1:
        from .router import split_robustness

        rob = split_robustness(t, ladder, list(range(args.seeds)), ref=args.ref, tol=args.tol)
        (out / "seeds.json").write_text(json.dumps(rob, indent=1))
        for r in rob["policies"]:
            log.info("%-34s acc %.3f +- %.3f  cost x%.2f +- %.2f over %d splits", r["policy"],
                     r["accuracy_mean"], r["accuracy_sd"], r["cost_ratio_mean"],
                     r["cost_ratio_sd"], r["n_splits"])
    for p in rep["policies"]:
        log.info("%-34s acc %.3f [%.3f, %.3f]  cost %.1f", p["policy"], p["accuracy"],
                 p["acc_lo"], p["acc_hi"], p["mean_cost"])
    if (df["corruption"] != "clean").any():
        srep = shift_report(df, costs, rep["ladder"], rep["tau"], model_ids)
        (out / "shift.json").write_text(json.dumps(srep, indent=1))
        for r in srep["per_corruption"]:
            log.info("%s: escalation %.2f -> %.2f, cascade acc %.3f -> %.3f", r["corruption"],
                     r["clean_escalation"], r["shifted_escalation"], r["clean_cascade_acc"],
                     r["shifted_cascade_acc"])
    log.info("wrote %s", out)


def cmd_serve(args, cfg):
    import uvicorn

    from .serve.gateway import Gateway, build_app

    samples = {s.qid: s for s in _samples(args, cfg)}
    pol = json.loads(Path(args.policy_file).read_text()) if args.policy_file else {}
    if args.tau is None and "tau" not in pol:
        log.warning("no policy file: using the untuned default tau=0.6 (run `foveate replay`)")
    ladder = [C.VisualConfig.parse(s) for s in (pol.get("ladder") or cfg["ladder"][args.dataset])]
    backends = dict(b.split("=", 1) for b in args.backends)
    gw = Gateway(samples, backends, {k: v["id"] for k, v in cfg["models"].items()}, ladder,
                 tau=args.tau if args.tau is not None else pol.get("tau", 0.6),
                 telemetry=C.results_root() / "serving" / "telemetry.jsonl",
                 store_res=_store_res(cfg, args.dataset))
    uvicorn.run(build_app(gw), host=args.host, port=args.port, log_level="warning")


def cmd_loadtest(args, cfg):
    import asyncio

    from .serve.loadgen import make_trace, run_trace

    samples = _samples(args, cfg)
    # Same seed for every policy -> identical arrivals and questions (comparable load).
    trace = make_trace(samples, args.n, args.rate, args.repeat, seed=cfg["seed"])
    warm = [t["qid"] for t in make_trace(samples, args.warmup, 1.0, 0.0, seed=cfg["seed"] + 1)]
    tag = args.tag or f"{args.policy.replace(':', '-')}_r{args.rate}"
    out = C.results_root() / "serving" / f"{tag}.jsonl"
    summ = asyncio.run(run_trace(args.url, trace, args.policy, out, warmup=warm))
    summ.update({"rate": args.rate, "repeat": args.repeat, "n": args.n, "seed": cfg["seed"],
                 "backend": "vllm serve (OpenAI API)"})
    out.with_suffix(".summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


def cmd_report(args, cfg):
    from .report import build_report

    print(build_report(C.results_root()))


# -- GPU kernels: profiling breakdown and visual-token pruning ----------------------

DEFAULT_VARIANTS = ["none", "temporal@0.75", "temporal@0.5", "temporal@0.25",
                    "random@0.5", "random@0.25", "temporal-thr@0.95", "temporal-thr@0.9"]


def _kernels_dir() -> Path:
    d = C.results_root() / "kernels"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _pruned(args, cfg):
    from .backends.hf_backend import HFBackend
    from .prune import PrunedPrefill
    from .utils import resolve_dtype

    b = HFBackend(C.model_id(cfg, args.model), dtype=resolve_dtype(args.dtype),
                  attn_implementation=args.attn)
    if getattr(args, "llm_attn", "gqa") == "repeat-kv":
        from . import llm_attn

        log.info("LLM attention: repeat K/V so SDPA can use its fused kernel (%s)",
                 "patched" if llm_attn.enable() else "nothing to patch in this Transformers")
    if getattr(args, "vision_attn", "loop") == "batched":
        from . import vision_attn

        log.info("batched vision window attention on %d blocks", vision_attn.enable(b.model))
    return PrunedPrefill(b, impl=args.impl)


def _one_sample(args):
    from .data import load_samples

    return load_samples(args.source, "full", tasks=getattr(args, "tasks", None), limit=1)[0]


def cmd_gpu_check(args, cfg):
    from .breakdown import gpu_check

    rep = gpu_check()
    (_kernels_dir() / "gpu_check.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


def cmd_breakdown(args, cfg):
    from .breakdown import (
        attention_sweep,
        dims_from_config,
        layer_breakdown,
        measured_for_roofline,
        profiler_table,
        roofline,
    )
    from .data.frames import FrameStore
    from .tokens import gpu_spec
    from .utils import gpu_name

    pp = _pruned(args, cfg)
    s = _one_sample(args)
    fb = FrameStore(None).load(s, args.frames, args.res, with_stats=False)
    tag = f"{args.model}_{args.frames}x{args.res}" + _tag(args)
    out = {"model": pp.b.model_id, "frames": args.frames, "res": args.res, "gpu": gpu_name(),
           "vision_attn": args.vision_attn, "llm_attn": args.llm_attn,
           "env": capture_env()}
    layer = layer_breakdown(pp, s, fb, warmup=args.warmup, repeats=args.repeats, nvtx=args.nvtx)
    out["layer_breakdown"] = layer
    spec = gpu_spec(out["gpu"]) or {}
    peak, bw = args.peak_tflops or spec.get("tflops"), args.mem_bw or spec.get("mem_bw")
    t, h, w = (int(v) for v in pp.b.build_inputs(s, fb)["video_grid_thw"][0])
    out["roofline"] = roofline(dims_from_config(pp.model.config), int(layer["llm_tokens"]),
                               (t, h, w), peak, bw, measured_for_roofline(layer))
    out["roofline_gpu"] = {"peak_tflops": peak, "mem_bw_gbs": bw}
    if args.attn_modes:
        out["attention_sweep"] = attention_sweep(pp, s, fb, modes=args.attn_modes,
                                                 warmup=args.warmup, repeats=args.repeats)
    if args.vision_attn == "loop":
        from . import vision_attn

        out["vision_attn_compare"] = vision_attn.compare(pp, s, fb, warmup=args.warmup,
                                                         repeats=args.repeats)
    if args.profiler:
        out["profiler_top"] = profiler_table(pp, s, fb, trace_path=_kernels_dir() / f"trace_{tag}.json")
    path = _kernels_dir() / f"breakdown_{tag}.json"
    path.write_text(json.dumps(out, indent=1, default=str))
    for r in out["roofline"]:
        log.info("%-44s %8.1f GFLOP  AI %7.1f  %-7s floor %7.1f ms  measured %s", r["component"],
                 r["gflop"], r["intensity"], r.get("bound", "?"), r.get("floor_ms", float("nan")),
                 f"{r['measured_ms']:.1f} ms" if "measured_ms" in r else "-")
    log.info("wrote %s", path)


def _tag(args) -> str:
    """File-name suffix for non-default attention settings."""
    t = ""
    if getattr(args, "vision_attn", "loop") == "batched":
        t += "_batchedvit"
    if getattr(args, "llm_attn", "gqa") == "repeat-kv":
        t += "_repeatkv"
    return t


def _variants(specs):
    from .prune import Variant

    return [Variant.parse(v) for v in specs]


def cmd_prune_bench(args, cfg):
    from .data.frames import FrameStore
    from .prune_eval import kernel_microbench, run_prune_bench

    out = {"env": capture_env(), "frames": args.frames, "res": args.res,
           "vision_attn": args.vision_attn, "llm_attn": args.llm_attn}
    if not args.micro_only:
        pp = _pruned(args, cfg)
        s = _one_sample(args)
        out["model"] = pp.b.model_id
        out["impl"] = pp.impl
        out["prefill"] = run_prune_bench(pp, s, FrameStore(None), args.frames, args.res,
                                         _variants(args.variants), warmup=args.warmup,
                                         repeats=args.repeats)
        hidden = pp.model.config.get_text_config().hidden_size
        del pp
        _free_gpu()
    else:
        hidden = 2048
    if args.micro or args.micro_only:
        out["microbench"] = kernel_microbench(n=args.micro_tokens, d=hidden, hw=args.micro_hw,
                                              device="cuda" if _has_cuda() else "cpu")
        for r in out["microbench"]:
            log.info("%-20s %s", r["impl"], f"{r['median_ms']:.3f} ms, {r['gbytes_per_s']:.0f} GB/s"
                     if "median_ms" in r else r.get("error"))
    path = _kernels_dir() / f"prune_bench_{args.model}_{args.frames}x{args.res}{_tag(args)}.json"
    path.write_text(json.dumps(out, indent=1, default=str))
    log.info("wrote %s", path)


def _has_cuda() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


def cmd_prune_eval(args, cfg):
    from .prune_eval import parse_configs, run_prune_eval, summarize_prune

    base = _kernels_dir() / f"prune_eval_{args.model}_{args.dataset}_{args.subset}{_tag(args)}"
    if args.gpus > 1 and args.shard is None:
        _spawn_shards(args, args.gpus)
    else:
        from .data import shard
        from .data.frames import FrameStore

        pp = _pruned(args, cfg)
        samples = shard(_samples(args, cfg), args.shard or 0, args.num_shards)
        configs = parse_configs(args.configs)
        baselines = parse_configs(args.baselines)
        frames = sorted({n for n, _ in configs + baselines})
        store = FrameStore(C.cache_root() / "frames", frame_counts=frames,
                           store_res=max(r for _, r in configs + baselines))
        out = base.parent / f"{base.name}.shard{args.shard or 0}.jsonl"
        n = run_prune_eval(pp, samples, store, configs, _variants(args.variants), baselines, out,
                           extra={"impl": pp.impl, "model": args.model, "llm_attn": args.llm_attn})
        log.info("wrote %d rows to %s", n, out)
        if args.shard is not None and args.num_shards > 1:
            return
    from .utils import read_jsonl

    rows = [r for f in sorted(base.parent.glob(f"{base.name}.shard*.jsonl")) for r in read_jsonl(f)]
    summ = summarize_prune(rows)
    base.with_suffix(".summary.json").write_text(json.dumps(summ, indent=1))
    for r in summ:
        log.info("%-8s %-18s n=%4d acc %.3f [%.3f, %.3f]  diff %+.3f [%+.3f, %+.3f]  tokens %6.0f  "
                 "prefill %.0f ms", r["config"], r["variant"], r["n"], r["accuracy"], r["acc_lo"],
                 r["acc_hi"], r.get("acc_diff", float("nan")), r.get("acc_diff_lo", float("nan")),
                 r.get("acc_diff_hi", float("nan")), r["video_tokens"], r["prefill_ms"])
    log.info("wrote %s", base.with_suffix(".summary.json"))


def cmd_kernels_report(args, cfg):
    from .kernels_report import build_kernels_report

    print(build_kernels_report(C.results_root()))


# -- parser ------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="foveate", description=__doc__)
    ap.add_argument("--config", default=None, help="YAML config (default: packaged default.yaml)")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("env", help="print GPU / library versions")

    p = sub.add_parser("download", help="fetch a dataset into $FOVEATE_DATA (default ./data)")
    p.add_argument("dataset", choices=["mvbench", "lingoqa", "synthetic"])
    p.add_argument("--tasks", default="all")
    p.add_argument("--keep-zips", action="store_true")

    p = sub.add_parser("profile", help="stage 1: batch-1 stage timing sweep (Transformers)")
    p.add_argument("--model", default="3b")
    p.add_argument("--source", default="synthetic", choices=["synthetic", "mvbench", "lingoqa"])
    p.add_argument("--tasks", default=None)
    p.add_argument("--frames", type=int, nargs="*")
    p.add_argument("--res", type=int, nargs="*")
    p.add_argument("--out-tokens", type=int)
    p.add_argument("--repeats", type=int)
    p.add_argument("--warmup", type=int)
    p.add_argument("--dtype", default="auto", help="auto = float16 on T4 (bf16 only on Ampere+)")
    p.add_argument("--attn", default="sdpa")
    p.add_argument("--peak-tflops", type=float)
    p.add_argument("--mem-bw", type=float)

    def grid_args(p):
        p.add_argument("--dataset", default="mvbench", choices=["mvbench", "lingoqa", "synthetic"])
        _subset_args(p)
        p.add_argument("--model", default="3b")
        p.add_argument("--configs", nargs="*", help="e.g. 4x224 8x448 (default: from config)")
        p.add_argument("--corruption", nargs="*", help="e.g. fog:3 night:3 blur:3")
        p.add_argument("--backend", choices=["auto", "vllm", "hf"], default="auto",
                       help="auto = vLLM, falling back to Transformers if vLLM fails to start")
        p.add_argument("--gpus", type=int, default=1, help="data-parallel: one process per GPU")
        p.add_argument("--shard", type=int, default=None)
        p.add_argument("--num-shards", type=int, default=1)
        p.add_argument("--batch-size", type=int, default=32)
        p.add_argument("--probe", type=int, default=16, help="batch-1 latency probe size")
        p.add_argument("--workers", type=int, default=4, help="frame-loading threads")
        p.add_argument("--dtype", default="auto",
                       help="auto = float16 on T4 (bf16 only on Ampere+)")
        p.add_argument("--attn", default="sdpa")
        p.add_argument("--gpu-mem", type=float, default=0.90)
        p.add_argument("--max-model-len", type=int, default=8192)
        p.add_argument("--max-num-seqs", type=int, default=None)
        p.add_argument("--tp", type=int, default=1, help="tensor parallel size (e.g. fp32 on 2xT4)")
        p.add_argument("--enforce-eager", action="store_true",
                       help="skip CUDA graphs (faster start-up, less memory)")

    grid_args(sub.add_parser("grid", help="stage 2: run configs over every question (vLLM)"))
    grid_args(sub.add_parser("shift", help="stage 4: rerun shift configs on corrupted frames"))

    p = sub.add_parser("smoke", help="first GPU check: 8 questions x 1-2 configs per model, "
                                     "every stage validated, results/smoke/SMOKE.md")
    p.add_argument("--dataset", default="synthetic", choices=["synthetic", "mvbench", "lingoqa"],
                   help="synthetic needs no download (default); mvbench needs `foveate download`")
    p.add_argument("--tasks", default=None)
    p.add_argument("--models", nargs="+", default=["3b"], help="e.g. 3b 7b")
    p.add_argument("--backend", choices=["auto", "vllm", "hf"], default="auto")
    p.add_argument("--profile", action="store_true", help="also time one profile setting (HF)")
    p.add_argument("--dtype", default="auto", help="auto = float16 on T4 (bf16 only on Ampere+)")
    p.add_argument("--gpu-mem", type=float, default=0.90)
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--enforce-eager", action="store_true")
    p.add_argument("--allow-cpu", action="store_true",
                   help="run without a GPU (CI integration test with a tiny model; not a GPU check)")

    p = sub.add_parser("judge", help="score LingoQA answers with Lingo-Judge")
    p.add_argument("--dataset", default="lingoqa")
    _subset_args(p)
    p.add_argument("--device", default=0)

    p = sub.add_parser("replay", help="stages 3-4: evaluate policies + shift from the grid cache")
    p.add_argument("--dataset", default="mvbench")
    _subset_args(p)
    p.add_argument("--ladder", nargs="*")
    p.add_argument("--ref", default=None, help="reference config (default: most accurate)")
    p.add_argument("--cost", default="latency_b1_ms", choices=["latency_b1_ms", "amortized_ms"])
    p.add_argument("--tol", type=float, default=0.0, help="accuracy the cascade may give up")
    p.add_argument("--seeds", type=int, default=0,
                   help="also refit and rescore every policy over this many calibration/test splits")

    p = sub.add_parser("serve", help="stage 5: policy gateway in front of vllm serve")
    p.add_argument("--dataset", default="mvbench")
    _subset_args(p)
    p.add_argument("--backends", nargs="+", default=["3b=http://localhost:8001", "7b=http://localhost:8002"])
    p.add_argument("--policy-file", default=None)
    p.add_argument("--tau", type=float, default=None)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)

    p = sub.add_parser("loadtest", help="stage 5: Poisson load against the gateway")
    p.add_argument("--dataset", default="mvbench")
    _subset_args(p)
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--policy", default="cascade", help="cascade or static:3b:16x448")
    p.add_argument("--rate", type=float, default=1.0, help="requests per second")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--repeat", type=float, default=0.3, help="share of repeated-clip requests")
    p.add_argument("--warmup", type=int, default=5, help="untimed sequential warm-up requests")
    p.add_argument("--tag", default=None)

    def kernel_args(p, frames=16, res=672):
        p.add_argument("--model", default="3b")
        p.add_argument("--source", default="synthetic", choices=["synthetic", "mvbench", "lingoqa"],
                       help="question used for timing (compute does not depend on pixel content)")
        p.add_argument("--frames", type=int, default=frames)
        p.add_argument("--res", type=int, default=res)
        p.add_argument("--dtype", default="auto", help="auto = float16 on T4")
        p.add_argument("--attn", default="sdpa")
        p.add_argument("--impl", default="auto", choices=["auto", "torch", "triton"],
                       help="pruning kernels: auto = Triton on CUDA")
        p.add_argument("--warmup", type=int, default=1)
        p.add_argument("--repeats", type=int, default=3)
        p.add_argument("--vision-attn", default="loop", choices=["loop", "batched"],
                       help="vision window attention: stock per-window loop, or one batched call")
        p.add_argument("--llm-attn", default="gqa", choices=["gqa", "repeat-kv"],
                       help="LLM attention: stock (enable_gqa; math kernel on T4) or repeat K/V "
                            "so SDPA can use its fused memory-efficient kernel")

    sub.add_parser("gpu-check", help="kernels: profilers, Triton codegen and SDPA kernels on this GPU")

    p = sub.add_parser("breakdown", help="kernels: prefill GPU time per component + T4 roofline")
    kernel_args(p)
    p.add_argument("--attn-modes", nargs="*", default=None,
                   help="also time these, e.g. sdpa sdpa:math sdpa:efficient sdpa:flash eager")
    p.add_argument("--profiler", action="store_true", help="torch.profiler kernel table + trace")
    p.add_argument("--nvtx", action="store_true", help="NVTX ranges for nsys")
    p.add_argument("--peak-tflops", type=float)
    p.add_argument("--mem-bw", type=float)

    p = sub.add_parser("prune-bench", help="kernels: prefill latency per pruning variant")
    kernel_args(p)
    p.set_defaults(warmup=2, repeats=5)
    p.add_argument("--variants", nargs="+", default=DEFAULT_VARIANTS)
    p.add_argument("--micro", action="store_true", help="also time the pruning step alone")
    p.add_argument("--micro-only", action="store_true", help="only the pruning-step microbenchmark")
    p.add_argument("--micro-tokens", type=int, default=4464)
    p.add_argument("--micro-hw", type=int, default=558)

    p = sub.add_parser("prune-eval", help="kernels: accuracy per pruning variant vs equal-token "
                                          "baselines (one vision encode per question)")
    p.add_argument("--dataset", default="mvbench", choices=["mvbench", "lingoqa", "synthetic"])
    _subset_args(p)
    p.add_argument("--model", default="3b")
    p.add_argument("--configs", nargs="+", default=["16x672"])
    p.add_argument("--variants", nargs="+", default=DEFAULT_VARIANTS)
    p.add_argument("--baselines", nargs="*", default=["8x672", "4x672", "16x448", "16x336"],
                   help="unpruned runs at fewer frames / lower resolution (equal-token baselines)")
    p.add_argument("--dtype", default="auto")
    p.add_argument("--attn", default="sdpa")
    p.add_argument("--impl", default="auto", choices=["auto", "torch", "triton"])
    p.add_argument("--vision-attn", default="loop", choices=["loop", "batched"])
    p.add_argument("--llm-attn", default="gqa", choices=["gqa", "repeat-kv"])
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--shard", type=int, default=None)
    p.add_argument("--num-shards", type=int, default=1)

    sub.add_parser("kernels-report", help="kernels: results/kernels/KERNELS_RESULTS.md + figures")

    sub.add_parser("report", help="figures + results/REPORT.md")
    return ap


COMMANDS = {
    "env": cmd_env, "download": cmd_download, "smoke": lambda a, c: __import__(
        "foveate.smoke", fromlist=["cmd_smoke"]).cmd_smoke(a, c), "profile": cmd_profile, "grid": cmd_grid,
    "shift": cmd_shift, "judge": cmd_judge, "replay": cmd_replay, "serve": cmd_serve,
    "loadtest": cmd_loadtest, "report": cmd_report, "gpu-check": cmd_gpu_check,
    "breakdown": cmd_breakdown, "prune-bench": cmd_prune_bench, "prune-eval": cmd_prune_eval,
    "kernels-report": cmd_kernels_report,
}


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    setup_logging(args.verbose)
    cfg = C.load_config(args.config)
    COMMANDS[args.cmd](args, cfg)


if __name__ == "__main__":
    main()
