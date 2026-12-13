"""Pruning kernels: the PyTorch reference, and the Triton kernels against it.

Triton runs on CPU through its interpreter (TRITON_INTERPRET=1). The variable is read
when kernels are defined, so those checks run in a fresh Python process.
"""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from foveate.kernels import reference as ref  # noqa: E402


def test_temporal_scores_reference():
    hw, t, d = 6, 4, 16
    x = torch.randn(t * hw, d)
    x[hw + 2] = 3 * x[2]  # same direction as the token one step earlier -> score 0
    s = ref.temporal_scores(x, hw)
    assert s.dtype == torch.float32 and s.shape == (t * hw,)
    assert torch.isinf(s[:hw]).all()  # the first time step is always kept
    assert abs(float(s[hw + 2])) < 1e-6
    cos = torch.nn.functional.cosine_similarity(x[hw + 5], x[5], dim=0)
    assert abs(float(s[hw + 5]) - (1 - float(cos))) < 1e-5


def test_select_keep_modes():
    s = torch.tensor([float("inf"), 0.5, 0.1, 0.9, 0.0, 0.3])
    assert ref.select_keep(s, keep_ratio=0.5).tolist() == [0, 1, 3]  # top-3, in original order
    assert ref.select_keep(s, threshold=0.8).tolist() == [0, 1, 3, 5]  # keep 1 - cos > 0.2
    with pytest.raises(ValueError):
        ref.select_keep(s)
    with pytest.raises(ValueError):
        ref.select_keep(s, keep_ratio=0.5, threshold=0.9)


def test_random_keep_is_seeded_sorted_and_unique():
    a = ref.random_keep(100, 30, seed=7, device="cpu")
    assert a.tolist() == ref.random_keep(100, 30, seed=7, device="cpu").tolist()
    assert a.tolist() == sorted(set(a.tolist())) and len(a) == 30


TRITON_SCRIPT = textwrap.dedent("""
    import torch
    from foveate.kernels import reference as ref, triton_prune as tp
    assert tp.available("cpu")
    torch.manual_seed(0)
    for n, hw, d, dt in [(40, 8, 64, torch.float32), (300, 30, 200, torch.float16),
                         (5, 8, 16, torch.float32), (17, 4, 513, torch.float16)]:
        x = torch.randn(n, d, dtype=dt)
        a, b = tp.temporal_scores(x, hw, block_m=8, block_d=64), ref.temporal_scores(x, hw)
        fin = torch.isfinite(b)
        assert torch.equal(torch.isinf(a), torch.isinf(b)), (n, hw)
        assert (a[fin] - b[fin]).abs().max().item() < 1e-3 if fin.any() else True
        idx = torch.tensor(sorted({0, n - 1, n // 2, n // 3}))
        assert torch.equal(tp.gather_rows(x, idx, block_m=4, block_d=64), x[idx])
    print("TRITON_OK")
""")


def test_triton_kernels_match_reference_in_interpreter():
    pytest.importorskip("triton")
    env = dict(os.environ, TRITON_INTERPRET="1")
    src = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    r = subprocess.run([sys.executable, "-c", TRITON_SCRIPT], env=env, capture_output=True,
                       text=True, timeout=600)
    assert "TRITON_OK" in r.stdout, r.stderr[-2000:]
