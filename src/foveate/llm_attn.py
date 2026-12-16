"""Keep LLM prefill attention on a fused fp16 kernel on GPUs without FlashAttention (T4).

What the Kaggle T4 run showed (Nsight Systems, Qwen2.5-VL-3B, 16 frames x 672 px):
LLM attention took 5.6 s of 10.0 s of GPU time and ran at under 2% of fp16 peak. Its
kernels were `volta_sgemm_*` (fp32 GEMMs without tensor cores), an fp32 softmax and fp32
elementwise ops. That is PyTorch's *math* SDPA backend, which materializes the L x L score
matrix and upcasts fp16 inputs to fp32.

Why it lands there: Qwen2.5-VL uses grouped-query attention (16 query heads, 2 KV heads).
Transformers passes `enable_gqa=True` to `scaled_dot_product_attention` when there is no
mask, which is the case in prefill. FlashAttention supports that, but it needs sm80. On sm75
the memory-efficient kernel is the only fused one, and it cannot take `enable_gqa`, so SDPA
falls back to math.

The fix: expand K and V to every query head first (`repeat_kv`, the path Transformers already
uses when a mask is present). The fused memory-efficient kernel then qualifies. The result
is mathematically the same attention: only the kernel changes. The cost is one copy of K and
V per layer, a few MB at these lengths.
"""

from __future__ import annotations

import contextlib

_STATE: dict = {}


def _sdpa_module():
    import importlib

    return importlib.import_module("transformers.integrations.sdpa_attention")


def enable() -> bool:
    """Make Transformers' SDPA path repeat K/V instead of passing enable_gqa. Process-wide."""
    mod = _sdpa_module()
    if not hasattr(mod, "use_gqa_in_sdpa"):
        return False  # this Transformers version has no GQA shortcut: nothing to undo
    if "orig" not in _STATE:
        _STATE["orig"] = mod.use_gqa_in_sdpa
    mod.use_gqa_in_sdpa = lambda *a, **k: False
    return True


def disable() -> None:
    mod = _sdpa_module()
    if "orig" in _STATE:
        mod.use_gqa_in_sdpa = _STATE.pop("orig")


@contextlib.contextmanager
def repeat_kv():
    enable()
    try:
        yield
    finally:
        disable()


def dispatch_check(heads: int = 16, kv_heads: int = 2, length: int = 2048, head_dim: int = 128) -> dict:
    """On a CUDA GPU: which SDPA kernels accept a GQA call, and how long each form takes."""
    import statistics

    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    F = torch.nn.functional
    q = torch.randn(1, heads, length, head_dim, device="cuda", dtype=torch.float16)
    kv = torch.randn(1, kv_heads, length, head_dim, device="cuda", dtype=torch.float16)
    rep = kv.repeat_interleave(heads // kv_heads, dim=1)
    out: dict = {}
    for name, be in [("efficient", SDPBackend.EFFICIENT_ATTENTION), ("math", SDPBackend.MATH)]:
        try:
            with sdpa_kernel([be]):
                F.scaled_dot_product_attention(q, kv, kv, is_causal=True, enable_gqa=True)
            torch.cuda.synchronize()
            out[f"gqa_{name}"] = "ok"
        except Exception as e:  # noqa: BLE001
            out[f"gqa_{name}"] = f"{type(e).__name__}: {str(e).strip().splitlines()[0][:120]}"

    def t(fn):
        for _ in range(2):
            fn()
        ms = []
        for _ in range(5):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            fn()
            b.record()
            torch.cuda.synchronize()
            ms.append(a.elapsed_time(b))
        return statistics.median(ms)

    out["default_enable_gqa_ms"] = t(lambda: F.scaled_dot_product_attention(
        q, kv, kv, is_causal=True, enable_gqa=True))
    out["default_repeat_kv_ms"] = t(lambda: F.scaled_dot_product_attention(
        q, kv.repeat_interleave(heads // kv_heads, dim=1),
        kv.repeat_interleave(heads // kv_heads, dim=1), is_causal=True))
    out["shape"] = {"heads": heads, "kv_heads": kv_heads, "length": length, "head_dim": head_dim}
    del rep
    return out
