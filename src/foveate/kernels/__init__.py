"""GPU kernels for visual-token pruning, with plain-PyTorch references.

`reference` is the specification: every Triton kernel in `triton_prune` must match it
(tests run the kernels on CPU through Triton's interpreter, TRITON_INTERPRET=1).
"""

from .reference import gather_rows, random_keep, select_keep, temporal_scores

__all__ = ["gather_rows", "random_keep", "select_keep", "temporal_scores"]
