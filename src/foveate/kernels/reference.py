"""Reference (plain PyTorch) visual-token pruning for Qwen2.5-VL video tokens.

After the vision merger, a video becomes `t * h * w` tokens in raster order
(t-major, then row, then column): token n sits at grid cell (t, i, j) with
n = t*h*w + i*w + j. The token at the same cell one temporal step earlier is
n - h*w. In a mostly static clip, many tokens barely change between steps, so
the language model re-reads near-duplicates.

Temporal-redundancy pruning scores each token by how much it changed:

    score[n] = 1 - cos(x[n], x[n - h*w])     for t >= 1
    score[n] = +inf                           for t == 0 (the first step is always kept)

and keeps either the top-k scores (a fixed budget) or every token whose cosine
similarity is below a threshold (a content-adaptive budget: static videos lose
more tokens than busy ones). Survivors keep their original order and their
original 3D M-RoPE position ids, so the model still knows where and when each
one came from.

These functions are the specification the Triton kernels are tested against.
"""

from __future__ import annotations

import torch

EPS = 1e-8


def temporal_scores(x: torch.Tensor, hw: int) -> torch.Tensor:
    """score[n] = 1 - cos(x[n], x[n-hw]); +inf on the first temporal step. fp32 out."""
    if x.ndim != 2:
        raise ValueError(f"expected [tokens, dim], got {tuple(x.shape)}")
    n = x.shape[0]
    out = torch.full((n,), float("inf"), dtype=torch.float32, device=x.device)
    if n > hw:
        a = x[hw:].float()
        b = x[:-hw].float()
        dot = (a * b).sum(-1)
        denom = torch.clamp(a.norm(dim=-1) * b.norm(dim=-1), min=EPS)
        out[hw:] = 1.0 - dot / denom
    return out


def select_keep(
    scores: torch.Tensor, keep_ratio: float | None = None, threshold: float | None = None
) -> torch.Tensor:
    """Indices of kept tokens, ascending (original order).

    keep_ratio: keep round(N * ratio) tokens with the highest scores (fixed budget).
    threshold:  keep tokens whose cosine similarity to the previous step is below it,
                i.e. score > 1 - threshold (content-adaptive budget).
    """
    if (keep_ratio is None) == (threshold is None):
        raise ValueError("give exactly one of keep_ratio or threshold")
    n = scores.numel()
    if keep_ratio is not None:
        if not 0.0 < keep_ratio <= 1.0:
            raise ValueError(f"keep_ratio must be in (0, 1], got {keep_ratio}")
        k = max(1, min(n, round(n * keep_ratio)))
        if k == n:
            return torch.arange(n, device=scores.device)
        # Ties (e.g. many identical frames) are broken by position, so the result
        # is deterministic: stable sort on -score.
        order = torch.sort(-scores, stable=True).indices[:k]
        return torch.sort(order).values
    return torch.nonzero(scores > (1.0 - threshold), as_tuple=False).flatten()


def random_keep(n: int, k: int, seed: int, device=None) -> torch.Tensor:
    """Baseline: k token indices chosen uniformly at random, ascending."""
    g = torch.Generator().manual_seed(int(seed) & 0x7FFFFFFF)
    idx = torch.randperm(n, generator=g)[: max(1, min(n, k))]
    return torch.sort(idx).values.to(device or "cpu")


def gather_rows(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """x[idx] for a [rows, dim] tensor."""
    return x.index_select(0, idx)
