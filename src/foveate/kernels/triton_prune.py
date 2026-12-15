"""Triton kernels for temporal-redundancy pruning (see `reference.py` for the spec).

Two kernels, both memory-bound (they read each visual token once or twice and do a
handful of FLOPs per byte):

* `temporal_scores`: one fused pass. Each program owns BLOCK_M tokens and walks the
  hidden dimension in BLOCK_D chunks, loading the token and its predecessor one step
  earlier (n - hw), and accumulating three fp32 reductions at once: a.b, |a|^2, |b|^2.
  The eager PyTorch version launches separate kernels for the product, the sum and
  each norm, and writes the fp32 upcasts of both inputs to memory first.
* `gather_rows`: copies the kept rows (any row width) into a compact buffer, the
  step that turns a keep-list into the shorter sequence the language model reads.

Selecting the top-k (or thresholding) stays in PyTorch: it is a sort over a few
thousand floats, not worth a custom kernel.

Correctness is tested on CPU with Triton's interpreter (TRITON_INTERPRET=1), against
the PyTorch reference. Speed can only be measured on a GPU (`foveate prune-bench`).
"""

from __future__ import annotations

import os

try:  # Triton is optional: CPU-only installs (and CI without it) fall back to PyTorch.
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:  # pragma: no cover - exercised only where Triton is missing
    HAVE_TRITON = False


def available(device) -> bool:
    """Triton can run here: a CUDA tensor, or any tensor under the interpreter."""
    if not HAVE_TRITON:
        return False
    if os.environ.get("TRITON_INTERPRET") == "1":
        return True
    return str(device).startswith("cuda")


if HAVE_TRITON:

    @triton.jit
    def _temporal_score_kernel(
        X, OUT, N, D, HW, stride_n,
        BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr, EPS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        row_ok = rows < N
        prev = rows - HW
        has_prev = row_ok & (prev >= 0)
        prev = tl.where(has_prev, prev, 0)  # never form an out-of-range address
        dot = tl.zeros([BLOCK_M], dtype=tl.float32)
        na = tl.zeros([BLOCK_M], dtype=tl.float32)
        nb = tl.zeros([BLOCK_M], dtype=tl.float32)
        for d0 in range(0, D, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            col_ok = cols < D
            a = tl.load(X + rows[:, None] * stride_n + cols[None, :],
                        mask=row_ok[:, None] & col_ok[None, :], other=0.0).to(tl.float32)
            b = tl.load(X + prev[:, None] * stride_n + cols[None, :],
                        mask=has_prev[:, None] & col_ok[None, :], other=0.0).to(tl.float32)
            dot += tl.sum(a * b, axis=1)
            na += tl.sum(a * a, axis=1)
            nb += tl.sum(b * b, axis=1)
        denom = tl.maximum(tl.sqrt(na) * tl.sqrt(nb), EPS)
        score = tl.where(has_prev, 1.0 - dot / denom, float("inf"))
        tl.store(OUT + rows, score, mask=row_ok)

    @triton.jit
    def _gather_rows_kernel(
        X, IDX, OUT, M, D, stride_x, stride_o,
        BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_d = tl.program_id(1)
        rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        row_ok = rows < M
        mask = row_ok[:, None] & (cols[None, :] < D)
        src = tl.load(IDX + rows, mask=row_ok, other=0)
        v = tl.load(X + src[:, None] * stride_x + cols[None, :], mask=mask, other=0.0)
        tl.store(OUT + rows[:, None] * stride_o + cols[None, :], v, mask=mask)


def _check(x):
    if not HAVE_TRITON:
        raise RuntimeError("Triton is not installed")
    if x.ndim != 2 or x.stride(1) != 1:
        raise ValueError("expected a [rows, dim] tensor with contiguous rows")


def temporal_scores(x, hw: int, block_m: int = 16, block_d: int = 256):
    """Fused 1 - cos(x[n], x[n-hw]) per token (fp32), +inf for the first temporal step."""
    import torch

    _check(x)
    n, d = x.shape
    out = torch.empty(n, dtype=torch.float32, device=x.device)
    grid = (triton.cdiv(n, block_m),)
    _temporal_score_kernel[grid](x, out, n, d, hw, x.stride(0),
                                 BLOCK_M=block_m, BLOCK_D=block_d, EPS=1e-8)
    return out


def gather_rows(x, idx, block_m: int = 16, block_d: int = 256):
    """out[i] = x[idx[i]] for a [rows, dim] tensor."""
    import torch

    _check(x)
    m, d = idx.numel(), x.shape[1]
    out = torch.empty((m, d), dtype=x.dtype, device=x.device)
    if m == 0:
        return out
    idx = idx.to(device=x.device, dtype=torch.int64).contiguous()
    grid = (triton.cdiv(m, block_m), triton.cdiv(d, block_d))
    _gather_rows_kernel[grid](x, idx, out, m, d, x.stride(0), out.stride(0),
                              BLOCK_M=block_m, BLOCK_D=block_d)
    return out
