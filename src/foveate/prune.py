"""Visual-token pruning between the vision encoder and the language model (Transformers).

Qwen2.5-VL normally runs vision encoder -> scatter video embeddings into the prompt ->
language model, all inside one `forward`. To prune, we run those steps ourselves:

    processor -> H2D -> [vision encoder] -> embed + scatter -> 3D M-RoPE ids
              -> [select kept video tokens] -> gather rows + ids -> [LLM prefill] -> logits

Text tokens are always kept. Kept video tokens keep their original order and their
original (t, h, w) position ids, gathered rather than recomputed, so pruning changes
what the model reads, not where it thinks each token came from.

The "keep everything" path is the unpruned model: tests check it reproduces the
logits of a normal `model(**inputs)` call. Every variant of one question reuses the
same vision-encoder output, so a sweep over pruning settings pays for the encoder once.

Timing uses CUDA events (GPU execution time). The vision encoder is not changed by
pruning: at most the LLM prefill gets cheaper.
"""

from __future__ import annotations

import inspect
import math
import time
from dataclasses import dataclass, field

from .data import Sample, stable_hash
from .data.frames import FrameBatch
from .kernels import reference as ref
from .prompts import mc_summary, option_letters, softmax_over_options

METHODS = ("none", "temporal", "temporal-thr", "random")


@dataclass
class Encoded:
    """One question after the vision encoder, ready to be pruned and prefilled."""

    embeds: object  # [1, L, D] prompt embeddings with video features scattered in
    position_ids: object  # [3, 1, L] M-RoPE ids (t, h, w)
    video_span: tuple[int, int]  # [start, end) of the (single, contiguous) video tokens
    grid: tuple[int, int, int]  # LLM token grid (t, h, w) after the 2x2 merger
    vision_ms: float
    h2d_ms: float
    preprocess_ms: float
    prompt_tokens: int
    timings: dict = field(default_factory=dict)

    @property
    def video_tokens(self) -> int:
        return self.video_span[1] - self.video_span[0]


@dataclass
class Variant:
    """How to prune: method plus either a keep ratio or a cosine threshold."""

    method: str = "none"
    keep: float | None = None  # fraction of video tokens kept (temporal, random)
    tau: float | None = None  # drop a token if cos(token, same cell one step earlier) >= tau

    @property
    def name(self) -> str:
        if self.method == "none":
            return "none"
        if self.method == "temporal-thr":
            return f"temporal-thr@{self.tau:g}"
        return f"{self.method}@{self.keep:g}"

    @classmethod
    def parse(cls, spec: str) -> Variant:
        """'none', 'temporal@0.5', 'random@0.25', 'temporal-thr@0.95'."""
        if spec == "none":
            return cls()
        method, _, val = spec.partition("@")
        if method not in METHODS or not val:
            raise ValueError(f"bad variant {spec!r}; e.g. none, temporal@0.5, random@0.5, "
                             "temporal-thr@0.95")
        v = float(val)
        return cls(method, tau=v) if method == "temporal-thr" else cls(method, keep=v)


def _call_with_supported(fn, **kw):
    """Call fn with only the keyword arguments its signature accepts (API drift guard)."""
    params = inspect.signature(fn).parameters
    if any(p.kind is p.VAR_KEYWORD for p in params.values()):
        return fn(**kw)
    return fn(**{k: v for k, v in kw.items() if k in params})


class PrunedPrefill:
    """Runs a Qwen2.5-VL `HFBackend` model with optional video-token pruning.

    impl: "torch" (reference), "triton" (fused kernels; GPU, or CPU under
    TRITON_INTERPRET=1) or "auto" (Triton when it can run on the model's device).
    """

    def __init__(self, backend, impl: str = "auto"):
        from .kernels import triton_prune

        self.b = backend
        self.torch = backend.torch
        self.model = backend.model
        self.inner = getattr(self.model, "model", self.model)
        self.lm = getattr(self.inner, "language_model", None) or self.inner.model
        self.merge = int(self.inner.config.vision_config.spatial_merge_size)
        if impl == "auto":
            impl = "triton" if triton_prune.available(self.model.device) else "torch"
        self.impl = impl
        self._tp = triton_prune

    # -- helpers --------------------------------------------------------------
    def _event(self):
        return self.b._event()

    def _ms(self, a, c):
        return self.b._ms(a, c)

    def _sync(self):
        if self.b._cuda:
            self.torch.cuda.synchronize()

    def _video_features(self, inputs):
        out = self.inner.get_video_features(inputs["pixel_values_videos"], inputs["video_grid_thw"])
        feats = getattr(out, "pooler_output", out)
        if isinstance(feats, (list, tuple)):
            feats = self.torch.cat(list(feats), dim=0)
        return feats

    def _positions(self, inputs):
        pos, _ = _call_with_supported(
            self.inner.get_rope_index,
            input_ids=inputs["input_ids"],
            mm_token_type_ids=inputs.get("mm_token_type_ids"),
            image_grid_thw=None,
            video_grid_thw=inputs["video_grid_thw"],
            second_per_grid_ts=inputs.get("second_per_grid_ts"),
            attention_mask=inputs.get("attention_mask"),
        )
        return pos

    # -- stage 1: everything up to (and including) the vision encoder ---------
    def encode(self, s: Sample, fb: FrameBatch) -> Encoded:
        torch = self.torch
        t0 = time.perf_counter()
        inputs = self.b.build_inputs(s, fb)
        pre_ms = (time.perf_counter() - t0) * 1e3
        self._sync()
        e0 = self._event()
        inputs = inputs.to(self.model.device)
        e1 = self._event()
        with torch.inference_mode():
            feats = self._video_features(inputs)
            e2 = self._event()
            ids = inputs["input_ids"]
            embeds = self.model.get_input_embeddings()(ids)
            vmask = ids[0] == self.b.video_token_id
            where = torch.nonzero(vmask).flatten()
            start, end = int(where[0]), int(where[-1]) + 1
            if end - start != where.numel() or where.numel() != feats.shape[0]:
                raise ValueError("expected one contiguous video span matching the features")
            embeds[0, start:end] = feats.to(embeds.dtype)
            pos = self._positions(inputs)
        self._sync()
        t, h, w = (int(v) for v in inputs["video_grid_thw"][0])
        return Encoded(
            embeds=embeds, position_ids=pos, video_span=(start, end),
            grid=(t, h // self.merge, w // self.merge),
            vision_ms=self._ms(e1, e2), h2d_ms=self._ms(e0, e1), preprocess_ms=pre_ms,
            prompt_tokens=int(ids.shape[1]),
        )

    # -- stage 2: choose the kept video tokens --------------------------------
    def keep_indices(self, enc: Encoded, v: Variant, seed_key: str = ""):
        torch = self.torch
        n = enc.video_tokens
        dev = enc.embeds.device
        if v.method == "none" or (v.keep is not None and v.keep >= 1.0):
            return torch.arange(n, device=dev)
        if v.method == "random":
            return ref.random_keep(n, round(n * v.keep), stable_hash(seed_key), device=dev)
        hw = enc.grid[1] * enc.grid[2]
        x = enc.embeds[0, enc.video_span[0]:enc.video_span[1]]
        if self.impl == "triton":
            scores = self._tp.temporal_scores(x.contiguous(), hw)
        else:
            scores = ref.temporal_scores(x, hw)
        if v.method == "temporal":
            return ref.select_keep(scores, keep_ratio=v.keep)
        return ref.select_keep(scores, threshold=v.tau)

    def _sequence(self, enc: Encoded, keep_video):
        """Kept positions in the full prompt: text before, kept video, text after."""
        torch = self.torch
        a, b = enc.video_span
        L = enc.embeds.shape[1]
        dev = enc.embeds.device
        return torch.cat([torch.arange(a, device=dev), keep_video.to(dev) + a,
                          torch.arange(b, L, device=dev)])

    # -- stage 3: prune + prefill, returns last-token logits ------------------
    def prefill(self, enc: Encoded, v: Variant, seed_key: str = ""):
        torch = self.torch
        with torch.inference_mode():
            e0 = self._event()
            keep_v = self.keep_indices(enc, v, seed_key)
            seq = self._sequence(enc, keep_v)
            if v.method == "none":
                embeds, pos = enc.embeds, enc.position_ids
            else:
                if self.impl == "triton":
                    embeds = self._tp.gather_rows(enc.embeds[0], seq).unsqueeze(0)
                else:
                    embeds = ref.gather_rows(enc.embeds[0], seq).unsqueeze(0)
                pos = enc.position_ids.index_select(2, seq)
            e1 = self._event()
            out = self.lm(inputs_embeds=embeds, position_ids=pos, use_cache=False)
            hidden = out[0] if isinstance(out, tuple) else out.last_hidden_state
            logits = self.model.lm_head(hidden[:, -1:, :])[0, -1]
            e2 = self._event()
        self._sync()
        return logits, {
            "variant": v.name, "kept_video_tokens": int(keep_v.numel()),
            "video_tokens": enc.video_tokens, "llm_tokens": int(seq.numel()),
            "prune_ms": self._ms(e0, e1), "prefill_ms": self._ms(e1, e2),
        }

    # -- multiple-choice answer from the last-token logits --------------------
    def answer(self, s: Sample, logits) -> dict:
        lp = self.torch.log_softmax(logits.float(), dim=-1)
        letters = option_letters(s)
        letter_lp = {L: float(lp[self.b.letter_ids[L]]) for L in letters if L in self.b.letter_ids}
        row = mc_summary(softmax_over_options(letter_lp, letters))
        row["correct"] = bool(row.get("pred") == s.answer)
        return row


def kept_fraction(row: dict) -> float:
    n = row.get("video_tokens") or 0
    return row["kept_video_tokens"] / n if n else math.nan
