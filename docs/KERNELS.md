# GPU kernels: prefill breakdown, T4 roofline and visual-token pruning

The profile in the main study showed that on a T4, Qwen2.5-VL-3B prefill grows faster than
linearly past about 2k visual tokens. At 16 frames x 672 px (4,464 visual tokens) the vision
encoder took about 2.4 s and LLM prefill about 5.9 s, while CPU preprocessing took about
0.2 s. This part of the project asks three questions:

1. **Where does that GPU time go**, and is each part compute-bound, memory-bound or
   launch-bound? (`foveate breakdown`)
2. **Can the vision encoder be made cheaper** without changing its output? (batched window
   attention, `--vision-attn batched`)
3. **Can the LLM read fewer visual tokens** without losing accuracy, and does that beat simply
   feeding fewer frames or lower resolution? (Triton pruning kernels, `foveate prune-bench`,
   `foveate prune-eval`)

Everything runs on the Transformers backend. vLLM's Qwen2.5-VL model computes positions from
`video_grid_thw` inside its own code, so cutting tokens between its vision encoder and its
prefill would mean forking the model. The notebook `notebooks/foveate_kernels_kaggle.ipynb`
runs all of it on Kaggle's free T4 x2. Measured results are at the end of this file.

## Why not a fused preprocessing kernel?

Preprocessing (processor: resize, normalize, patchify) measured about 213 ms of about 8.7 s
end to end at 16 x 672, roughly 2.5%. A perfect kernel would save at most that, so the work
goes to the vision encoder and prefill instead.

## 1. Breakdown and roofline (`src/foveate/breakdown.py`)

**Per-component timing.** Forward hooks on every `visual.blocks.N.attn|mlp` and every
`layers.N.self_attn|mlp` record a CUDA event and a CPU timestamp before and after each module.
Event pairs give GPU time between two points of the stream. Whatever is not inside an
attention or MLP module (norms, residual adds, embeddings, the patch merger, lm_head, and idle
gaps) is reported as `other`.

How to read it:

* GPU time close to the analytic floor: the kernel is as fast as the hardware allows.
* GPU time far above the floor, and CPU issue time about equal to GPU time: **launch-bound**.
  The GPU waits for Python. The torch.profiler table confirms this: the summed kernel time is
  much smaller than the event time.
* GPU time far above the floor, and kernels busy: inefficient kernels (for example, unfused
  attention that writes the score matrix to memory).

**Roofline.** `roofline()` counts FLOPs and the minimum bytes moved for each component,
using shapes from the model config:

| Component | FLOPs | Minimum bytes |
|---|---|---|
| projections and MLP (GEMMs) | 2 x tokens x parameters | weights once + activations in/out |
| attention core, fused | 2 x heads x head_dim x L² (causal) | Q, K, V, O once |
| attention core, unfused (eager/math) | same | + K/V repeated per head, scores and probabilities written and read |
| vision window attention | 4 x hidden x patches x 64 | Q, K, V, O once |

Arithmetic intensity is FLOPs divided by bytes. On a T4, 65 TFLOP/s fp16 divided by 320 GB/s
gives a ridge point of about 203 FLOP/byte. Above it a component is compute-bound, below it
memory-bound. The floor is `max(FLOPs / peak, bytes / bandwidth)`. The measured/floor ratio is
a lower bound on the inefficiency, because real kernels move more than the minimum bytes.

**Attention sweep.** The same prefill with eager attention, and with SDPA restricted to its
math, memory-efficient and flash kernels (`torch.nn.attention.sdpa_kernel`). FlashAttention
kernels need sm80, so on a T4 those rows record the error, which is expected. The default
`sdpa` row shows which kernel PyTorch actually picked.

**Nsight Systems.** With `--nvtx`, every hooked module pushes an NVTX range. The notebook runs
`nsys profile -t cuda,nvtx` when `nsys` is available or can be installed, then exports the
kernel and NVTX summaries as CSV. If not, the torch.profiler Chrome trace
(`trace_*.json`) opens in Perfetto. `ncu` usually fails on shared cloud GPUs because
performance counters are locked (`ERR_NVGPUCTRPERM`), which is why bandwidth and FLOP numbers
come from the analytic model rather than from hardware counters.

## 2. Batched window attention for the vision encoder (`src/foveate/vision_attn.py`)

Most Qwen2.5-VL vision blocks use windowed attention: each 112 px window (64 patches) attends
only to itself. With FlashAttention-2 all windows go to one varlen kernel. Without FA2, which
is every T4, Transformers splits the sequence and **calls attention once per window**, after a
`.tolist()` that forces a GPU-to-CPU sync in every block. At 16 x 672 that is hundreds of
tiny calls per block and thousands per clip.

`vision_attn.enable(model)` replaces that loop with one call per block:

```
plan (once per cu_seqlens tensor): idx [n_windows, max_len] gather indices, valid [n_windows, max_len]
Q, K, V = q[idx], k[idx], v[idx]                          # [n_windows, heads, max_len, head_dim]
out = scaled_dot_product_attention(Q, K, V, attn_mask=valid[:, None, None, :])
out = out.transpose(1, 2)[valid]                          # back to token order
```

Full-attention blocks have equal-length sequences, one per temporal slice, so they become a
plain reshape with no mask. The plan is cached per `cu_seqlens` tensor: the encoder reuses the
same two tensors in every block, so the per-block syncs disappear. Padded query rows attend to
valid keys and are dropped, so no row is ever fully masked. Output equals the stock loop up to
floating-point summation order. The tests check this on a tiny model, and `breakdown` reports
the maximum difference on the real model.

## 3. Visual-token pruning before prefill (`src/foveate/prune.py`, `src/foveate/kernels/`)

**Where tokens are cut.** After the vision encoder and its 2x2 merger, Qwen2.5-VL video tokens
form a (t, h, w) grid in t-major order: token `n = t*h*w + i*w + j`. The token at the same cell
one temporal step earlier is `n - h*w`. Pruning happens between the encoder and the LLM:

```
processor -> H2D -> vision encoder -> embed + scatter -> M-RoPE ids (t, h, w)
          -> score -> select -> gather rows + ids -> LLM prefill -> logits
```

Text tokens are always kept. Kept video tokens keep their order and their **original 3D
position ids**, gathered rather than recomputed, so pruning changes what the model reads, not
where it thinks each token came from. Keeping every token reproduces `model(**inputs)` logits
exactly, and the tests check this.

**Scorer.** `score(n) = 1 - cos(x_n, x_{n-hw})`, which is how much a token changed since the
previous temporal step. The first step is always kept (`+inf`). Two selection modes:

* `temporal@k`: keep the fraction `k` with the largest change (fixed budget).
* `temporal-thr@tau`: drop every token whose cosine to its predecessor is at least `tau`.
  The budget then adapts to content: a static scene keeps few tokens, a busy one keeps many.

`random@k` keeps a seeded random fraction `k` and is the control: a scorer that does not beat
random has learned nothing.

**Triton kernels (`kernels/triton_prune.py`).** The specification is `kernels/reference.py`,
and the tests compare the two under `TRITON_INTERPRET=1`.

* `_temporal_score_kernel`: the grid is `ceil(N / BLOCK_M)` programs, and each program owns
  `BLOCK_M` = 16 tokens. It walks the hidden dimension in `BLOCK_D` = 256 chunks. For each
  chunk it loads a `[BLOCK_M, BLOCK_D]` tile of the tokens and of their predecessors
  (`rows - HW`, clamped to a safe address and masked), upcasts both to fp32 in registers, and
  accumulates three reductions at once: `a·b`, `|a|²` and `|b|²`. After the loop it writes
  one fp32 score per token. Each input byte is read once per role and nothing intermediate
  touches memory. The eager version materializes fp32 copies and launches separate kernels
  for the product, the sum and each norm.
* `_gather_rows_kernel`: a 2D grid over (row blocks, column blocks). It loads `BLOCK_M`
  indices and copies those rows in `BLOCK_D` chunks into a compact buffer: the shorter
  sequence the LLM reads.
* Top-k or threshold selection stays in PyTorch. It is a sort of a few thousand floats.

Both kernels are memory-bound by construction: a few FLOPs per byte, far below the ridge
point. The meaningful measure is achieved bandwidth against the T4's 320 GB/s, which is what
`prune-bench --micro` reports, next to eager PyTorch and `torch.compile`. Even if this step
became free, it is small next to prefill. **The speedup comes from the LLM reading fewer
tokens**, and the kernels keep the cost of deciding which tokens to drop negligible.

**What pruning cannot save.** The vision encoder runs before pruning, so its time is untouched.
That is why section 2 exists.

## 4. Evaluation protocol (`src/foveate/prune_eval.py`)

* **Questions:** the fixed-seed MVBench pilot subset (stratified by task), capped with
  `--limit`. No pruning setting is tuned on these questions. Every variant is reported.
* **One vision encode per question.** Every variant reuses it, so a sweep pays for the encoder
  once.
* **Equal-token baselines:** the unpruned model on fewer frames or lower resolution (`8x672`,
  `4x672`, `16x448`, `16x336`). Pruning is only worth it if it beats these at a similar token
  count.
* **Statistics:** accuracy with a 95% bootstrap interval, and change versus the full input on
  the same questions with a paired bootstrap.
* **Latency:** `prune-bench` runs warm-up passes, then repeated runs per variant on one
  question, and reports the median with min-max. CUDA events measure GPU time.
* **Resumable:** rows are appended per question, and finished (question, config, variant)
  triples are skipped on restart. Sharded over both GPUs.

## Results: first T4 run (Kaggle, Dec 15 2026)

Qwen2.5-VL-3B in fp16 on a Tesla T4, with torch 2.11, transformers 5.20.2 and Triton 3.6.
Files are in [results/kernels_2026-12-15](results/kernels_2026-12-15/), and the full report is
[KERNELS_RESULTS.md](results/kernels_2026-12-15/KERNELS_RESULTS.md). The breakdown at
16 x 672 is one timed pass, and the other settings are medians of 3.

**1. LLM attention is the bottleneck, and it runs on the wrong kernel.** At 16 frames x 672 px
(4,464 visual tokens, synthetic clip), the vision encoder took 2,783 ms and LLM prefill took
7,230 ms. LLM attention alone took 5,582 ms, which is 56% of vision + prefill GPU time. It
reached 1.7% of fp16 peak against an analytic fused floor of 94 ms. The LLM MLP ran at 23% of
peak.

Nsight Systems shows why. LLM attention runs on `volta_sgemm_128x64_tn/nn` (fp32 GEMMs, no
tensor cores), an fp32 softmax (`cunn_SoftMaxForward<float>`) and fp32 elementwise adds. That
is PyTorch's math SDPA fallback, which writes the full L x L score matrix in fp32. Its share
grows with L², which is the superlinear prefill seen in the main profile. The fix
(`--llm-attn repeat-kv`, `src/foveate/llm_attn.py`) is measured in the next section.

**2. Batching the vision encoder's window attention did not help.** It measured 0.95x to 1.04x
across 4 to 16 frames, with output identical to the loop. The stock path does launch about
18,000 memory-efficient attention kernels per 16 x 672 clip (median 20 µs each), but removing
the loop did not shorten vision time, so the launch overhead is not the limiting factor. The
vision encoder runs at 10 to 20% of peak in attention and MLP alike.

**3. Pruning cuts prefill superlinearly.** At 4,464 visual tokens with the Triton kernels:

| Variant | Visual tokens kept | Prefill ms | Prefill saving | Vision + prefill saving |
|---|---|---|---|---|
| none | 4,464 | 6,582 | - | - |
| temporal@0.75 | 3,348 | 3,810 | 42% | 30% |
| temporal@0.5 | 2,232 | 2,170 | 67% | 48% |
| temporal@0.25 | 1,116 | 800 | 88% | 63% |
| random@0.5 | 2,232 | 2,190 | 67% | 48% |

Keeping half the tokens costs a third of the time, which is the L² attention again.

**4. The Triton scorer is 12x faster than eager PyTorch and near the bandwidth limit.** The
score kernel alone took 0.124 ms against 1.491 ms eager, at 258 GB/s, which is 81% of the T4's
320 GB/s. The whole pruning step (score, select, gather) took 0.538 ms with Triton, 0.669 ms with
`torch.compile` and 1.852 ms eager. Either way, under 1 ms against seconds of prefill.

**5. On MVBench, which tokens are kept does not matter.** On 200 questions (fixed seed,
stratified, lite tasks), MVBench clips at the 16 x 672 budget average 1,856 visual tokens.
Accuracy is flat within noise from the full input down to 464 tokens:

| Setting | Visual tokens | Accuracy | Change vs full, paired 95% CI |
|---|---|---|---|
| 16 x 672, full | 1,856 | 64.5% | - |
| temporal-thr@0.9 (content-adaptive) | 1,492 | 64.0% | -0.5 [-3.5, +2.5] |
| temporal@0.5 | 928 | 63.5% | -1.0 [-4.5, +2.5] |
| random@0.5 | 928 | 66.0% | +1.5 [-1.5, +5.0] |
| 8 x 672, no pruning | 928 | 65.0% | +0.5 [-4.5, +6.0] |
| 4 x 672, no pruning | 464 | 64.5% | +0.0 [-5.5, +6.0] |

Temporal pruning, random pruning and fewer frames are indistinguishable at equal token
budgets. The prefill saving is real, but it comes from a shorter sequence, not from choosing
better tokens. A benchmark whose answers depend on fine temporal detail would be needed to
separate the methods.

## Results: the fused-attention fix (Kaggle, Dec 16 2026)

The follow-up notebook ran the stock path and the fix in the same session. Files are in
[results/kernels_2026-12-16](results/kernels_2026-12-16/).

**The root cause is confirmed.** `gpu-check` on the T4 shows that SDPA's memory-efficient
kernel rejects `enable_gqa=True` ("No available kernel"), so only the math path accepts it.
On one attention call at 2,048 tokens (16 query heads, 2 KV heads), the GQA call took
25.5 ms and the same call with K/V repeated took 1.8 ms, which is 14x.

**Prefill is 2.7x faster at 4,464 visual tokens, with the same answers.**

| | Stock (`enable_gqa`) | `--llm-attn repeat-kv` |
|---|---|---|
| LLM prefill, ms | 4,985 (median of 3) | 1,833 (median of 5, prune-bench) |
| LLM attention, GPU ms | 4,049 | 598 (one pass) |
| LLM attention, % of fp16 peak | 2.3% | 15.7% |
| Attention kernels (Nsight) | fp32 `volta_sgemm` + fp32 softmax | fp16 `fmha_cutlassF_..._sm75` (memory-efficient) |
| MVBench accuracy, 200 questions | 64.5% | 64.5% (every variant unchanged) |

With the fix, LLM attention drops from 57% to 15% of vision + prefill GPU time, and the
vision encoder (2.2 to 2.3 s) becomes the largest cost.

**Fix and pruning stack.** With the fix, prefill at 4,464 tokens is 1,833 ms unpruned, 745 ms
with temporal@0.5 (59% less) and 391 ms with temporal@0.25. Against the stock unpruned
prefill (4,985 ms), the fix plus keeping half the tokens is 6.7x faster. Pruning saves less
in relative terms once attention is fused, because attention no longer grows as fast with L.

## Commands

```bash
foveate gpu-check                                    # nsys/ncu, Triton tl.dot on sm75, SDPA kernels
foveate breakdown --frames 16 --res 672 --profiler --attn-modes sdpa sdpa:math sdpa:efficient sdpa:flash eager
foveate prune-bench --frames 16 --res 672 --micro    # add --vision-attn batched for the ViT fix
foveate prune-eval --dataset mvbench --pilot --tasks lite --limit 200 --gpus 2
foveate kernels-report                               # results/kernels/KERNELS_RESULTS.md + figures
```

## What is and is not verified

* Verified on CPU in CI: the Triton kernels against the reference under the interpreter, the
  pruned prefill path (keeping everything reproduces the model's logits, positions are
  gathered correctly, the Triton path equals the PyTorch path), batched vision attention
  against the stock loop, the breakdown, the roofline and the report.
* Measured on a T4 (Dec 15 2026): the breakdown, the nsys capture, pruning latency, the
  kernel microbenchmark, batched vision attention, and MVBench accuracy under pruning.
* Measured on a T4 (Dec 16 2026): the `--llm-attn repeat-kv` fix, stock against fixed in
  one session.
* Not yet measured: the attention sweep at 16 x 672 (skipped in both runs).
