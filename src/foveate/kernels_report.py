"""`foveate kernels-report`: results/kernels/*.json -> KERNELS_RESULTS.md + figures.

Only reads files the GPU commands wrote; if a file is missing its section says so.
Nothing here produces a number that was not measured (roofline floors are labelled as
analytic).
"""

from __future__ import annotations

import json
from pathlib import Path


def _load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def _f(x, nd=1, pct=False):
    if x is None:
        return "-"
    try:
        return f"{100 * x:.{nd}f}%" if pct else f"{x:.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def breakdown_md(b: dict) -> list[str]:
    L = b["layer_breakdown"]
    attn = f", LLM attention: {b['llm_attn']}" if b.get("llm_attn", "gqa") != "gqa" else ""
    out = [f"### Prefill breakdown: {b['model']}, {b['frames']} frames x {b['res']} px "
           f"({int(L['video_tokens'])} visual tokens) on {b.get('gpu')}{attn}", "",
           "| Component | GPU ms | CPU ms (issue time) | calls | share of vision+prefill |",
           "|---|---|---|---|---|"]
    total = L["vision_ms"] + L["prefill_ms"]
    for k in ("vision.attn", "vision.mlp", "vision.other", "llm.attn", "llm.mlp", "llm.other"):
        g = L.get(f"{k}_gpu_ms")
        if g is None:
            continue
        out.append(f"| {k} | {_f(g)} | {_f(L.get(f'{k}_cpu_ms'))} | {int(L.get(f'{k}_calls', 0)) or '-'} "
                   f"| {_f(g / total, pct=True)} |")
    out += ["", f"Vision encoder {_f(L['vision_ms'])} ms, LLM prefill {_f(L['prefill_ms'])} ms "
            f"(medians of {int(L['repeats'])} runs).", "",
            "| Component (analytic) | GFLOP | MB moved | FLOP/byte | bound on this GPU | floor ms "
            "| measured ms | % of peak |", "|---|---|---|---|---|---|---|---|"]
    for r in b["roofline"]:
        out.append(f"| {r['component']} | {_f(r['gflop'])} | {_f(r['mbytes'])} | {_f(r['intensity'])} "
                   f"| {r.get('bound', '-')} | {_f(r.get('floor_ms'), 2)} | {_f(r.get('measured_ms'))} "
                   f"| {_f(r.get('pct_of_peak'))} |")
    g = b.get("roofline_gpu") or {}
    if g.get("peak_tflops"):
        out += ["", f"Ridge point: {g['peak_tflops']} TFLOP/s / {g['mem_bw_gbs']} GB/s = "
                f"{g['peak_tflops'] * 1e3 / g['mem_bw_gbs']:.0f} FLOP/byte (spec-sheet numbers)."]
    if b.get("attention_sweep"):
        out += ["", "| Attention implementation | vision ms | prefill ms | peak GB | note |",
                "|---|---|---|---|---|"]
        for r in b["attention_sweep"]:
            if r.get("ok"):
                out.append(f"| {r['attn']} | {_f(r['vision_ms'])} | {_f(r['prefill_ms'])} "
                           f"| {_f(r.get('peak_mem_gb'), 2)} | |")
            else:
                out.append(f"| {r['attn']} | - | - | - | {r['error'][:90]} |")
    if b.get("vision_attn_compare"):
        out += ["", "| Vision window attention | vision ms (min-max) | speedup | max abs diff |",
                "|---|---|---|---|"]
        for r in b["vision_attn_compare"]:
            out.append(f"| {r['vision_attn']} | {_f(r['vision_ms'])} ({_f(r['vision_min_ms'])}-"
                       f"{_f(r['vision_max_ms'])}) | {_f(r.get('speedup_vs_loop'), 2)} "
                       f"| {_f(r.get('max_abs_diff_vs_loop'), 6)} |")
    if b.get("profiler_top"):
        out += ["", "| Top kernels (torch.profiler, one pass) | calls | self GPU ms | % |",
                "|---|---|---|---|"]
        for r in b["profiler_top"][:12]:
            out.append(f"| `{r['name'][:70]}` | {r['calls']} | {_f(r['self_device_ms'])} | {_f(r['pct'])} |")
    return out + [""]


def bench_md(p: dict) -> list[str]:
    out = []
    if p.get("prefill"):
        out += [f"### Prefill latency per pruning variant ({p['frames']}x{p['res']}, "
                f"kernels: {p.get('impl')}, vision attention: {p.get('vision_attn', 'loop')}, "
                f"LLM attention: {p.get('llm_attn', 'gqa')})", "",
                "| Variant | kept / visual tokens | LLM tokens | prefill ms (min-max) | prune ms "
                "| prefill saving | vision+prefill saving |", "|---|---|---|---|---|---|---|"]
        for r in p["prefill"]:
            out.append(f"| {r['variant']} | {r['kept_video_tokens']}/{r['video_tokens']} | {r['llm_tokens']} "
                       f"| {_f(r['prefill_ms'])} ({_f(r['prefill_min_ms'])}-{_f(r['prefill_max_ms'])}) "
                       f"| {_f(r['prune_ms'], 2)} | {_f(r.get('prefill_saving'), pct=True)} "
                       f"| {_f(r.get('vision_plus_prefill_saving'), pct=True)} |")
        out.append("")
    if p.get("microbench"):
        out += ["### Pruning step alone (score + select + gather)", "",
                "| Implementation | median ms | min-max | achieved GB/s | output matches eager |",
                "|---|---|---|---|---|"]
        for r in p["microbench"]:
            if "error" in r:
                out.append(f"| {r['impl']} | - | - | - | {r['error'][:80]} |")
            else:
                out.append(f"| {r['impl']} | {_f(r['median_ms'], 3)} | {_f(r['min_ms'], 3)}-"
                           f"{_f(r['max_ms'], 3)} | {_f(r['gbytes_per_s'], 0)} | "
                           f"{r.get('matches_eager', '-')} |")
        out.append("")
    return out


def eval_md(summ: list[dict], label: str = "") -> list[str]:
    out = [f"### Accuracy vs visual tokens (MVBench, paired with the unpruned full input){label}", "",
           "| Config | Variant | n | accuracy [95% CI] | change vs full [95% CI] | visual tokens "
           "| prefill ms |", "|---|---|---|---|---|---|---|"]
    for r in summ:
        diff = (f"{100 * r['acc_diff']:+.1f} [{100 * r['acc_diff_lo']:+.1f}, {100 * r['acc_diff_hi']:+.1f}]"
                if "acc_diff" in r else "-")
        out.append(f"| {r['config']} | {r['variant']} | {r['n']} | {100 * r['accuracy']:.1f} "
                   f"[{100 * r['acc_lo']:.1f}, {100 * r['acc_hi']:.1f}] | {diff} "
                   f"| {r['video_tokens']:.0f} | {_f(r['prefill_ms'], 0)} |")
    return out + [""]


def eval_figure(summ: list[dict], path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups: dict[str, list[dict]] = {}
    full_cfg = max(summ, key=lambda r: r["video_tokens"])["config"]
    for r in summ:
        if r["variant"] == "none":
            key = "full input" if r["config"] == full_cfg else "fewer frames / lower res (no pruning)"
        else:
            key = r["variant"].split("@")[0]
        groups.setdefault(key, []).append(r)
    style = {"full input": ("#111111", "*"), "fewer frames / lower res (no pruning)": ("#7a7a7a", "s"),
             "temporal": ("#1f6fb2", "o"), "temporal-thr": ("#2a9d8f", "D"), "random": ("#d1495b", "^")}
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for key, rs in groups.items():
        rs = sorted(rs, key=lambda r: r["video_tokens"])
        c, m = style.get(key, ("#555555", "o"))
        x = [r["video_tokens"] for r in rs]
        y = [100 * r["accuracy"] for r in rs]
        err = [[100 * (r["accuracy"] - r["acc_lo"]) for r in rs], [100 * (r["acc_hi"] - r["accuracy"]) for r in rs]]
        ax.errorbar(x, y, yerr=err, color=c, marker=m, ms=6, lw=1.4 if len(rs) > 1 else 0,
                    capsize=3, label=key, elinewidth=0.8)
        for r in rs:
            if key in ("fewer frames / lower res (no pruning)",):
                ax.annotate(r["config"], (r["video_tokens"], 100 * r["accuracy"]), fontsize=7,
                            xytext=(4, -10), textcoords="offset points", color=c)
    ax.set_xlabel("visual tokens the LLM reads")
    ax.set_ylabel("MVBench accuracy (%)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def breakdown_figure(b: dict, path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    L = b["layer_breakdown"]
    keys = ["vision.attn", "vision.mlp", "vision.other", "llm.attn", "llm.mlp", "llm.other"]
    vals = [L.get(f"{k}_gpu_ms", 0.0) for k in keys]
    colors = ["#1f6fb2", "#6fa8dc", "#cfe2f3", "#b45f06", "#f6b26b", "#fce5cd"]
    fig, ax = plt.subplots(figsize=(7.5, 1.9))
    left = 0.0
    for k, v, c in zip(keys, vals, colors):
        ax.barh([0], [v], left=left, color=c, edgecolor="white")
        if v > 0.06 * sum(vals):
            ax.text(left + v / 2, 0, f"{k}\n{v:.0f} ms", ha="center", va="center", fontsize=7)
        left += v
    ax.set_yticks([])
    ax.set_xlabel("GPU ms (vision encoder, then LLM prefill)")
    ax.set_title(f"{b['frames']}x{b['res']} px, {int(L['video_tokens'])} visual tokens, {b.get('gpu')}",
                 fontsize=9)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def build_kernels_report(root: Path) -> str:
    kd = root / "kernels"
    figs = kd / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    md = ["# GPU kernels: prefill breakdown and visual-token pruning", "",
          "Generated by `foveate kernels-report` from the JSON files in this folder.", ""]
    chk = _load(kd / "gpu_check.json")
    if chk:
        md += ["## Environment", "", "```", json.dumps(chk, indent=1)[:3000], "```", ""]
    found = False
    for p in sorted(kd.glob("breakdown_*.json")):
        b = _load(p)
        md += breakdown_md(b)
        f = breakdown_figure(b, figs / f"{p.stem}.png")
        md += [f"![breakdown]({f.relative_to(kd).as_posix()})", ""]
        found = True
    for p in sorted(kd.glob("prune_bench_*.json")):
        md += bench_md(_load(p))
        found = True
    for p in sorted(kd.glob("prune_eval_*.summary.json")):
        summ = _load(p)
        if summ:
            md += eval_md(summ, ", LLM attention: repeat-kv" if "repeatkv" in p.name else "")
            f = eval_figure(summ, figs / f"{p.name.replace('.summary.json', '')}.png")
            md += [f"![accuracy vs tokens]({f.relative_to(kd).as_posix()})", ""]
            found = True
    if not found:
        md += ["No GPU results yet: run the kernels notebook (notebooks/foveate_kernels_kaggle.ipynb)."]
    text = "\n".join(md) + "\n"
    (kd / "KERNELS_RESULTS.md").write_text(text)
    return text
