"""Batched window attention for the Qwen2.5-VL vision encoder (non-FlashAttention GPUs).

Qwen2.5-VL's ViT runs windowed attention in most blocks (each 112 px window, 64 patches,
attends only to itself) and full attention in a few. With FlashAttention-2 the windows
go to one varlen kernel. Without it (every T4: FA2 needs sm80), Transformers falls back to

    lengths = cu_seqlens[1:] - cu_seqlens[:-1]        # .tolist(): a GPU->CPU sync per block
    for q, k, v in zip(*torch.split(..., lengths)):    # one SDPA call per window
        attention(q, k, v)

which at 16 frames x 672 px is hundreds of tiny attention calls per block, thousands per
clip, each a few microseconds of GPU work behind tens of microseconds of Python and launch
overhead. This module replaces that loop with one padded, batched SDPA call per block:

    windows -> [n_windows, heads, max_len, head_dim] (gather, padding masked out)
            -> one scaled_dot_product_attention -> scatter back to the token order

The packing plan (gather indices + key mask) is computed once per distinct `cu_seqlens`
tensor (the encoder reuses the same two tensors in every block), so the per-block syncs go
away too. Output equals the loop up to floating-point summation order; tests check it on
a tiny model, and `foveate breakdown` reports the max difference on the real one.
"""

from __future__ import annotations

import contextlib
import types


def _plan(torch, cu_seqlens):
    lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
    starts = cu_seqlens[:-1].tolist()
    n, max_len = len(lengths), max(lengths)
    dev = cu_seqlens.device
    ar = torch.arange(max_len, device=dev)
    st = torch.tensor(starts, device=dev).unsqueeze(1)
    ln = torch.tensor(lengths, device=dev).unsqueeze(1)
    valid = ar.unsqueeze(0) < ln  # [n, max_len]
    idx = torch.where(valid, st + ar.unsqueeze(0), torch.zeros_like(st))
    uniform = min(lengths) == max_len
    return idx, valid, uniform, n, max_len


def _batched_forward(self, hidden_states, cu_seqlens, position_embeddings=None,
                     max_seqlen=None, **kwargs):
    torch = self._fv_torch
    F = torch.nn.functional
    S = hidden_states.shape[0]
    q, k, v = self.qkv(hidden_states).reshape(S, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
    cos, sin = position_embeddings
    q, k = self._fv_rope(q, k, cos, sin)  # [S, H, d]
    cache = self._fv_cache
    hit = cache.get(id(cu_seqlens))
    if hit is None or hit[0] is not cu_seqlens:
        if len(cache) > 4:
            cache.clear()
        hit = (cu_seqlens, _plan(torch, cu_seqlens))
        cache[id(cu_seqlens)] = hit
    idx, valid, uniform, n, max_len = hit[1]
    if uniform:  # equal-length sequences (full-attention blocks): a plain reshape, no mask
        Q, K, V = (t.reshape(n, max_len, self.num_heads, -1).transpose(1, 2) for t in (q, k, v))
        mask = None
    else:
        Q, K, V = (t[idx].transpose(1, 2) for t in (q, k, v))  # [n, H, max_len, d]
        mask = valid[:, None, None, :]
    out = F.scaled_dot_product_attention(Q, K, V, attn_mask=mask, scale=self.scaling)
    out = out.transpose(1, 2)  # [n, max_len, H, d]
    out = out.reshape(S, -1) if uniform else out[valid].reshape(S, -1)
    return self.proj(out.contiguous())


def _attention_modules(model):
    for m in model.modules():
        if type(m).__name__.endswith("VisionAttention") and hasattr(m, "qkv"):
            yield m


def enable(model) -> int:
    """Patch every vision attention module of a loaded model; returns how many."""
    import importlib

    import torch

    n = 0
    for m in _attention_modules(model):
        mod = importlib.import_module(type(m).__module__)
        m._fv_torch = torch
        m._fv_rope = mod.apply_rotary_pos_emb_vision
        m._fv_cache = {}
        m._fv_orig = m.forward
        m.forward = types.MethodType(_batched_forward, m)
        n += 1
    return n


def disable(model) -> None:
    for m in _attention_modules(model):
        if hasattr(m, "_fv_orig"):
            m.forward = m._fv_orig
            for a in ("_fv_orig", "_fv_cache", "_fv_rope", "_fv_torch"):
                delattr(m, a)


@contextlib.contextmanager
def batched(model):
    enable(model)
    try:
        yield
    finally:
        disable(model)


def compare(pp, s, fb, warmup: int = 1, repeats: int = 3) -> list[dict]:
    """Vision-encoder time with the stock per-window loop vs one batched call per block."""
    import statistics

    torch = pp.torch
    rows, feats = [], {}
    for mode in ("loop", "batched"):
        ctx = batched(pp.model) if mode == "batched" else contextlib.nullcontext()
        with ctx:
            for _ in range(warmup):
                pp.encode(s, fb)
            encs = [pp.encode(s, fb) for _ in range(repeats)]
        a, b = encs[-1].video_span
        feats[mode] = encs[-1].embeds[0, a:b].float()
        ms = sorted(e.vision_ms for e in encs)
        rows.append({"vision_attn": mode, "vision_ms": statistics.median(ms), "vision_min_ms": ms[0],
                     "vision_max_ms": ms[-1], "repeats": repeats})
    diff = (feats["loop"] - feats["batched"]).abs()
    rows[1]["max_abs_diff_vs_loop"] = float(diff.max())
    rows[1]["mean_abs_feature"] = float(feats["loop"].abs().mean())
    rows[1]["speedup_vs_loop"] = rows[0]["vision_ms"] / rows[1]["vision_ms"]
    del torch
    return rows
