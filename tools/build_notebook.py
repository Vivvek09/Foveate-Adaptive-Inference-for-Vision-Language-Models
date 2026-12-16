"""Build the self-contained Kaggle notebooks.

notebooks/foveate_kaggle.ipynb runs every stage of the study with a single MODE switch;
notebooks/foveate_kernels_kaggle.ipynb runs the GPU-kernel work (prefill breakdown,
roofline, Nsight capture, visual-token pruning). Both embed the package source (so they
work without cloning the repo). Rebuild after changing the code:
    python tools/build_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EMBED_GLOBS = ["pyproject.toml", "README.md", "LICENSE", "requirements-gpu.txt",
               "src/foveate/**/*.py", "src/foveate/configs/*.yaml", "scripts/*.sh", "docs/*.md"]


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


def embedded_files() -> dict[str, str]:
    files = {}
    for pat in EMBED_GLOBS:
        for p in sorted(ROOT.glob(pat), key=lambda q: q.relative_to(ROOT).as_posix()):
            if "__pycache__" in p.parts:
                continue
            files[str(p.relative_to(ROOT))] = p.read_text()
    return files


def build() -> dict:
    files = embedded_files()
    cells = [
        md("""
# Foveate: Adaptive Inference for Vision-Language Models (Kaggle T4 x2)

**Before you run:** *Settings → Accelerator → GPU T4 x2* and *Settings → Internet → On*.
Then set `MODE` below and use *Run All*. Results land in `/kaggle/working/foveate_results`
(kept after the session ends) and are zipped at the end for download.

| Stage | Command | What it does |
|---|---|---|
| 1 Profile | `profile` | where batch-1 latency goes (load, ViT, prefill, decode), CUDA events |
| 2 Benchmark | `grid` | every question × every frames/resolution/model config, cached |
| 3 Optimize | `replay` | baselines vs rules vs cascade vs oracle, on a held-out half |
| 4 Shift evaluation | `shift` + `replay` | fog/night/blur: does the cascade spend more on harder inputs? |
| 5 Serve | `serve` + `loadtest` | vLLM (3B on GPU0, 7B-AWQ on GPU1) + gateway under Poisson load |

Three modes (see `docs/MODES.md` for the exact outputs of each):

* `MODE = "smoke"`: run this first. 8 generated questions through 1-2 configs per model, every
  link checked (model load, video decode, preprocessing, inference, metrics, storage). Writes
  `smoke/SMOKE.md` with PASS/WARN/FAIL per check and stops.
* `MODE = "pilot"`: a fixed-seed 30% of the questions (stratified by task, same questions every time).
* `MODE = "full"`: everything. Every GPU step is resumable: if the session dies, re-run the notebook
  and finished questions are skipped (as long as `/kaggle/working/foveate_results` was kept, e.g.
  via *Save Version*).

No runtime is promised here: the first smoke run is what measures it on your session.
"""),
        code("""
# ---- settings -------------------------------------------------------------
MODE = "smoke"          # "smoke" (first GPU check), "pilot" (fixed 30%) or "full"
TASKS = "auto"          # "all", "lite" (skips the 11 GB Perception zip), or "auto" (lite if disk < 45 GB free)
RUN_PROFILE = True
RUN_7B = True           # the escalation model (7B-AWQ, needs vLLM, runs on GPU 1)
RUN_SHIFT = True        # stage 4; the longest step in full mode
RUN_LINGOQA = True      # driving demo (Google Drive download; skipped on failure)
RUN_SERVING = True      # stage 5
GPUS = None             # None = all visible GPUs

import os, shutil, subprocess
WORK = "/kaggle/working/foveate" if os.path.isdir("/kaggle") else os.path.abspath("foveate")
os.environ["FOVEATE_RESULTS"] = "/kaggle/working/foveate_results" if os.path.isdir("/kaggle") else os.path.abspath("foveate_results")
os.environ["FOVEATE_DATA"] = "/tmp/foveate_data"        # big, not kept after the session
os.environ["FOVEATE_CACHE"] = "/tmp/foveate_data/frame_cache"
os.makedirs(os.environ["FOVEATE_DATA"], exist_ok=True)
free_gb = shutil.disk_usage("/tmp").free / 2**30
if TASKS == "auto":
    TASKS = "all" if free_gb > 45 else "lite"
if GPUS is None:
    GPUS = max(1, len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().splitlines()))
MODELS = "3b 7b" if RUN_7B else "3b"
print(f"MODE={MODE} TASKS={TASKS} GPUS={GPUS} MODELS={MODELS} free disk in /tmp: {free_gb:.0f} GB")
"""),
        code("""
# Optional: a Hugging Face token from Kaggle secrets (Add-ons -> Secrets, name HF_TOKEN)
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    print("HF token loaded")
except Exception:
    print("no HF token (fine for public models and MVBench)")
"""),
        md("## 0 · Write the package and install it\nThe next cell writes the Foveate source (identical to the GitHub repo) into `/kaggle/working/foveate`."),
        code("FILES = " + json.dumps(files, indent=0, ensure_ascii=False) + """

for rel, text in FILES.items():
    path = os.path.join(WORK, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
os.chdir(WORK)
print(f"wrote {len(FILES)} files to {WORK}")
"""),
        code("""
# Installs a vLLM build matching the GPU driver, then foveate itself (~5 min).
!bash scripts/setup_gpu.sh
!foveate env
"""),
        code("""
# Download weights once, before two GPU workers race for them.
from huggingface_hub import snapshot_download
for m in ["Qwen/Qwen2.5-VL-3B-Instruct"] + (["Qwen/Qwen2.5-VL-7B-Instruct-AWQ"] if RUN_7B else []):
    snapshot_download(m)
print("weights cached")
"""),
        md("""
## Smoke test (always runs first)

`foveate smoke` runs 8 generated questions (encoded as real MP4s, so PyAV decoding is exercised)
through the smoke configs, 3B on GPU 0 and 7B-AWQ on GPU 1, each in its own process, and checks
every stage. It also times one CUDA-event profile setting. If anything FAILs, the notebook stops
here: read `smoke/SMOKE.md` and the per-model logs next to it.
"""),
        code("""
r = subprocess.run(["foveate", "smoke", "--models", *MODELS.split(), "--profile"])
R = os.environ["FOVEATE_RESULTS"]
from IPython.display import Markdown, display
display(Markdown(open(f"{R}/smoke/SMOKE.md").read()))
if r.returncode != 0:
    raise SystemExit("smoke test failed: fix this before the long runs (see the table above)")
if MODE == "smoke":
    subprocess.run(["foveate", "report"])
    print("smoke mode: done. Set MODE = 'pilot' and run again for the experiments.")
"""),
        md("""
## 1 · Profile: where does the time go?

Batch-1 Transformers runs with CUDA events around the vision encoder and every decode
step, over frames × resolution on synthetic frames (compute does not depend on pixel
content).
"""),
        code("""
if MODE == "smoke":
    raise SystemExit("MODE='smoke' stops after the smoke test (this is expected)")
if RUN_PROFILE:
    !foveate profile --model 3b --source synthetic
"""),
        code("""
import json, pandas as pd
R = os.environ["FOVEATE_RESULTS"]
p = f"{R}/profile/3b_synthetic.summary.json"
if os.path.exists(p):
    df = pd.DataFrame(json.load(open(p)))
    cols = ["sweep","frames","res","out_tokens","visual_tokens","load_ms","preprocess_ms","vision_ms","prefill_ms","decode_ms","tpot_ms","e2e_ms","peak_mem_gb","vision_mfu","prefill_mfu"]
    display(df[[c for c in cols if c in df]].round(2))
"""),
        md("## 2 · Quality grid on MVBench\nEvery question through every config once; answers, confidences, tokens and costs are cached under `results/mvbench_<mode>/`."),
        code("!foveate download mvbench --tasks {TASKS}"),
        code("!foveate grid --dataset mvbench --{MODE} --tasks {TASKS} --model 3b --gpus {GPUS}"),
        code("""
if RUN_7B:
    !foveate grid --dataset mvbench --{MODE} --tasks {TASKS} --model 7b --gpus {GPUS}
"""),
        md("## 3 + 4 · Shifted copies, then replay every policy\n`shift` reruns the ladder on fog / night / blur frames. `replay` evaluates static configs, learned rules, the confidence cascade, rules+cascade and the oracle on a held-out half, plus the drift study."),
        code("""
if RUN_SHIFT:
    !foveate shift --dataset mvbench --{MODE} --tasks {TASKS} --model 3b --gpus {GPUS}
    if RUN_7B:
        !foveate shift --dataset mvbench --{MODE} --tasks {TASKS} --model 7b --gpus {GPUS}
"""),
        code("""
!foveate replay --dataset mvbench --{MODE} --tasks {TASKS}
rep = json.load(open(f"{R}/mvbench_{MODE}/replay/summary.json"))
print("reference:", rep["reference"], "| ladder:", " -> ".join(rep["ladder"]), "| tau:", round(rep["tau"], 3))
print("cost metric:", rep["cost_metric"], rep.get("cost_note") or "")
display(pd.DataFrame(rep["policies"])[["policy","baseline","accuracy","acc_lo","acc_hi","mean_cost","cost_saving","acc_diff","acc_diff_lo","acc_diff_hi","escalation_rate"]].round(3))
print("\\n".join(rep["verdicts"]))
display(pd.DataFrame([{k: v for k, v in e.items() if not k.startswith("examples")} | {"policy": k2} for k2, e in rep["escalation"].items()]).round(3))
display(pd.DataFrame(rep["confidence"]).round(3))
"""),
        md("## Driving demo · LingoQA\n500 driving-scene questions with free-form answers scored by Lingo-Judge. Google Drive sometimes rate-limits the download; the notebook skips this part if it fails."),
        code("""
if RUN_LINGOQA:
    ok = subprocess.run(["foveate", "download", "lingoqa"]).returncode == 0
    if ok:
        !foveate grid --dataset lingoqa --{MODE} --model 3b --gpus {GPUS}
        if RUN_7B:
            !foveate grid --dataset lingoqa --{MODE} --model 7b --gpus {GPUS}
        !foveate judge --dataset lingoqa --{MODE}
        !foveate replay --dataset lingoqa --{MODE}
    else:
        print("LingoQA download failed: see README > Troubleshooting")
"""),
        md("## 5 · Serving under load\nOne vLLM server per T4 (3B on GPU 0, 7B-AWQ on GPU 1), the Foveate gateway in front, and an open-loop Poisson load test comparing the cascade with the best fixed config."),
        code("""
if RUN_SERVING:
    os.environ["MODE"], os.environ["TASKS"] = MODE, TASKS
    os.environ["SERVE_7B"] = "1" if RUN_7B else "0"
    !bash scripts/serve_and_load.sh
"""),
        md("## Report"),
        code("""
!foveate report
from IPython.display import Image, Markdown
display(Markdown(open(f"{R}/REPORT.md").read().split("![")[0][:20000]))
import glob
for f in sorted(glob.glob(f"{R}/figures/*.png")):
    print(os.path.basename(f)); display(Image(filename=f, width=720))
"""),
        code("""
shutil.make_archive("/kaggle/working/foveate_results", "zip", R) if os.path.isdir("/kaggle") else None
print("download foveate_results.zip from the Output tab; copy results/ into your GitHub repo")
"""),
    ]
    return _notebook(cells)


def write_files_cell(files: dict[str, str]) -> dict:
    return code("FILES = " + json.dumps(files, indent=0, ensure_ascii=False) + """

for rel, text in FILES.items():
    path = os.path.join(WORK, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
os.chdir(WORK)
print(f"wrote {len(FILES)} files to {WORK}")
""")


def build_kernels() -> dict:
    files = embedded_files()
    cells = [
        md("""
# Foveate GPU kernels: prefill breakdown, T4 roofline and visual-token pruning

**Before you run:** *Settings → Accelerator → GPU T4 x2* and *Settings → Internet → On*, then
*Run All*. Everything lands in `/kaggle/working/foveate_results/kernels` and is zipped at the end.
See `docs/KERNELS.md` for what each step measures and how the Triton kernels are tiled.

| Step | Command | Output |
|---|---|---|
| 1 Check | `gpu-check` | nsys / ncu present? Triton `tl.dot` fp16 on sm75? which SDPA kernels run? |
| 2 Breakdown | `breakdown` | GPU ms for vision attn/MLP and LLM attn/MLP, attention-backend sweep, roofline, torch.profiler trace, vision window attention loop vs batched |
| 3 Nsight | `nsys profile ... foveate breakdown --nvtx` | `.nsys-rep` timeline + kernel summary (if nsys can be installed) |
| 4 Pruning latency | `prune-bench --micro` | prefill ms per pruning variant; the pruning step alone, eager vs torch.compile vs Triton; repeated with batched vision attention |
| 5 Pruning accuracy | `prune-eval` | MVBench accuracy per variant vs the full input and vs fewer frames / lower resolution |
| 6 Report | `kernels-report` | `KERNELS_RESULTS.md` + figures |

Transformers backend only (vLLM does not let us cut tokens between its vision encoder and
its prefill without forking its model code). Every number in the report comes from this run.
"""),
        code("""
# ---- settings -------------------------------------------------------------
MODEL = "3b"
FRAMES, RES = 16, 672            # 4,464 visual tokens: the setting where prefill turned superlinear
BREAKDOWN_EXTRA = ["8x672", "16x448", "4x672"]   # smaller settings for the scaling picture
RUN_NSYS = True
RUN_EVAL = True
EVAL_LIMIT = 200                 # MVBench questions (fixed-seed, stratified by task)
TASKS = "lite"                   # skips the 11 GB perception zip
GPUS = None                      # None = all visible GPUs

import os, subprocess, shutil, json, glob
WORK = "/kaggle/working/foveate" if os.path.isdir("/kaggle") else os.path.abspath("foveate")
R = "/kaggle/working/foveate_results" if os.path.isdir("/kaggle") else os.path.abspath("foveate_results")
os.environ["FOVEATE_RESULTS"] = R
os.environ["FOVEATE_DATA"] = "/tmp/foveate_data"
os.environ["FOVEATE_CACHE"] = "/tmp/foveate_data/frame_cache"
os.makedirs(os.environ["FOVEATE_DATA"], exist_ok=True)
if GPUS is None:
    GPUS = max(1, len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().splitlines()))
K = f"{R}/kernels"
os.makedirs(K, exist_ok=True)
print(f"GPUS={GPUS} results in {K}")
"""),
        md("## 0 · Write the package and install it (no vLLM needed here)"),
        write_files_cell(files),
        code("""
!pip install -q -e ".[data,hf]"
!foveate env
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen2.5-VL-3B-Instruct")
print("weights cached")
"""),
        md("## 1 · What can this GPU run?"),
        code("""
!foveate gpu-check
"""),
        md("""
## 2 · Where does prefill GPU time go?

Forward hooks around every vision block and every LLM layer record CUDA events (GPU time)
and CPU timestamps (time spent issuing work). The roofline compares each component's
measured time with its analytic floor on a T4 (65 TFLOP/s fp16, 320 GB/s). The attention
sweep reruns the same prefill with eager attention and with each SDPA kernel PyTorch has.
"""),
        code("""
!foveate breakdown --model {MODEL} --frames {FRAMES} --res {RES} --repeats 3 --profiler --attn-modes sdpa sdpa:math sdpa:efficient sdpa:flash eager
for spec in BREAKDOWN_EXTRA:
    n, r = spec.split("x")
    !foveate breakdown --model {MODEL} --frames {n} --res {r} --repeats 3
"""),
        md("""
## 3 · Nsight Systems timeline

Kaggle images do not always ship `nsys`. This cell looks for it, tries NVIDIA's apt package,
and otherwise skips (the torch.profiler trace from step 2, `trace_*.json`, opens in
[Perfetto](https://ui.perfetto.dev) instead). NVTX ranges label vision / LLM / attention / MLP.
"""),
        code("""
def find_nsys():
    for c in [shutil.which("nsys")] + sorted(glob.glob("/usr/local/cuda*/bin/nsys")) + sorted(glob.glob("/opt/nvidia/nsight-systems/*/bin/nsys")):
        if c and os.path.exists(c):
            return c
    return None

NSYS = find_nsys()
if RUN_NSYS and NSYS is None:
    cmds = ["apt-get update -qq", "apt-get install -y -qq nsight-systems-cli || apt-get install -y -qq "
            "$(apt-cache search --names-only '^nsight-systems-[0-9]' | awk '{print $1}' | sort | tail -1)"]
    for c in cmds:
        subprocess.run(c, shell=True)
    NSYS = find_nsys() or shutil.which("nsys")
print("nsys:", NSYS)
if RUN_NSYS and NSYS:
    out = f"{K}/nsys_{MODEL}_{FRAMES}x{RES}"
    subprocess.run([NSYS, "profile", "-t", "cuda,nvtx", "--force-overwrite", "true", "-o", out,
                    "foveate", "breakdown", "--model", MODEL, "--frames", str(FRAMES), "--res", str(RES),
                    "--warmup", "1", "--repeats", "1", "--nvtx"])
    for rep in ["cuda_gpu_kern_sum", "nvtx_sum"]:
        r = subprocess.run([NSYS, "stats", "--report", rep, "--format", "csv", "--output", f"{out}_{rep}", out + ".nsys-rep"],
                           capture_output=True, text=True)
        print(rep, "->", f"{out}_{rep}.csv" if r.returncode == 0 else r.stderr[-500:])
"""),
        md("""
## 4 · Pruning latency

The Qwen2.5-VL token grid is (time, height, width). The temporal scorer compares each visual
token with the token at the same spatial cell one time step earlier (cosine distance, one
fused Triton pass) and keeps the most-changed tokens; text tokens and the first time step
are always kept, and kept tokens keep their original 3D position ids. `random@k` is the
control. The microbenchmark times only the pruning step.
"""),
        code("""
!foveate prune-bench --model {MODEL} --frames {FRAMES} --res {RES} --micro
# Same, with the vision encoder's window attention batched into one call per block.
!foveate prune-bench --model {MODEL} --frames {FRAMES} --res {RES} --vision-attn batched
"""),
        md("""
## 5 · Pruning accuracy on MVBench

One vision encode per question, shared by every pruning variant. The equal-token baselines
run the unpruned model on fewer frames or lower resolution: pruning only earns its place if
it beats those at the same token count. Sharded over both GPUs; resumable if the session dies.
"""),
        code("""
if RUN_EVAL:
    !foveate download mvbench --tasks {TASKS}
    !foveate prune-eval --dataset mvbench --pilot --tasks {TASKS} --limit {EVAL_LIMIT} --model {MODEL} --gpus {GPUS}
"""),
        md("## 6 · Report"),
        code("""
!foveate kernels-report > /dev/null
from IPython.display import Image, Markdown, display
display(Markdown(open(f"{K}/KERNELS_RESULTS.md").read().split("![")[0][:30000]))
for f in sorted(glob.glob(f"{K}/figures/*.png")):
    print(os.path.basename(f)); display(Image(filename=f, width=720))
shutil.make_archive("/kaggle/working/foveate_kernels_results", "zip", K) if os.path.isdir("/kaggle") else None
print("download foveate_kernels_results.zip from the Output tab")
"""),
    ]
    return _notebook(cells)


def build_followup() -> dict:
    """Short follow-up run: the fused-attention fix for T4 prefill (about 30-40 min)."""
    files = embedded_files()
    cells = [
        md("""
# Foveate GPU kernels, follow-up: fused attention for T4 prefill

The first kernels run showed LLM attention taking 5.6 s of 10.0 s of GPU time at 4,464 visual
tokens, on fp32 `sgemm` kernels: PyTorch's math SDPA fallback. `--llm-attn repeat-kv` expands
K/V to every head so the fused memory-efficient kernel can run (see `src/foveate/llm_attn.py`).
This notebook measures the fix: one breakdown + Nsight capture, prefill latency per pruning
variant, and a 200-question accuracy check. *GPU T4 x2*, *Internet On*, *Run All*.
"""),
        code("""
MODEL, FRAMES, RES = "3b", 16, 672
EVAL_LIMIT, TASKS = 200, "lite"
import os, subprocess, shutil, json, glob
WORK = "/kaggle/working/foveate" if os.path.isdir("/kaggle") else os.path.abspath("foveate")
R = "/kaggle/working/foveate_results" if os.path.isdir("/kaggle") else os.path.abspath("foveate_results")
os.environ["FOVEATE_RESULTS"] = R
os.environ["FOVEATE_DATA"] = "/tmp/foveate_data"
os.environ["FOVEATE_CACHE"] = "/tmp/foveate_data/frame_cache"
os.makedirs(os.environ["FOVEATE_DATA"], exist_ok=True)
GPUS = max(1, len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().splitlines()))
K = f"{R}/kernels"
os.makedirs(K, exist_ok=True)
"""),
        write_files_cell(files),
        code("""
!pip install -q -e ".[data,hf]"
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen2.5-VL-3B-Instruct")
"""),
        md("## 1 · Does SDPA accept GQA on its fused kernel here?"),
        code("""
!foveate gpu-check
print(json.dumps(json.load(open(f"{K}/gpu_check.json")).get("sdpa_gqa"), indent=1))
"""),
        md("## 2 · Breakdown with the fix (stock run for comparison, then nsys)"),
        code("""
!foveate breakdown --model {MODEL} --frames {FRAMES} --res {RES} --repeats 3
!foveate breakdown --model {MODEL} --frames {FRAMES} --res {RES} --repeats 3 --llm-attn repeat-kv
NSYS = shutil.which("nsys") or next(iter(sorted(glob.glob("/usr/local/cuda*/bin/nsys"))), None)
if NSYS:
    out = f"{K}/nsys_{MODEL}_{FRAMES}x{RES}_repeatkv"
    subprocess.run([NSYS, "profile", "-t", "cuda,nvtx", "--force-overwrite", "true", "-o", out,
                    "foveate", "breakdown", "--model", MODEL, "--frames", str(FRAMES), "--res", str(RES),
                    "--warmup", "1", "--repeats", "1", "--nvtx", "--llm-attn", "repeat-kv"])
    for rep in ["cuda_gpu_kern_sum", "nvtx_sum"]:
        subprocess.run([NSYS, "stats", "--report", rep, "--format", "csv", "--output", f"{out}_{rep}", out + ".nsys-rep"])
"""),
        md("## 3 · Prefill latency per pruning variant, with the fix"),
        code("""
!foveate prune-bench --model {MODEL} --frames {FRAMES} --res {RES} --llm-attn repeat-kv
"""),
        md("## 4 · Accuracy check: the fix must not change answers"),
        code("""
!foveate download mvbench --tasks {TASKS}
!foveate prune-eval --dataset mvbench --pilot --tasks {TASKS} --limit {EVAL_LIMIT} --model {MODEL} --gpus {GPUS} --llm-attn repeat-kv --variants none temporal@0.5 random@0.5 temporal-thr@0.9 --baselines 8x672
"""),
        code("""
!foveate kernels-report > /dev/null
from IPython.display import Markdown, display
display(Markdown(open(f"{K}/KERNELS_RESULTS.md").read().split("![")[0][:30000]))
for f in glob.glob(f"{K}/*.sqlite"):
    os.remove(f)  # large; the .nsys-rep has the same data
shutil.make_archive("/kaggle/working/foveate_kernels_followup", "zip", K) if os.path.isdir("/kaggle") else None
print("download foveate_kernels_followup.zip from the Output tab")
"""),
    ]
    return _notebook(cells)


def _notebook(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


if __name__ == "__main__":
    for name, nb in [("foveate_kaggle.ipynb", build()), ("foveate_kernels_kaggle.ipynb", build_kernels()),
                     ("foveate_kernels_followup_kaggle.ipynb", build_followup())]:
        out = ROOT / "notebooks" / name
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(nb, indent=1))
        print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB)")
