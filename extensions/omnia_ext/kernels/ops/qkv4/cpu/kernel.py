"""qkv4 on the CPU: the reference, rounded to the activations' dtype (what CI checks the harness
with on every host, §6.12; not a fast path).

    CpuQkv4  ``warmup`` (nothing to build) and ``__call__`` on numpy arrays
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from omnia_ext.kernels.ops.qkv4.base import Qkv4Kernel
from omnia_ext.kernels.ops.qkv4.reference import QkvReference
from omnia_ext.kernels.ops.qmv4.spec import QmvSpec


class CpuQkv4(Qkv4Kernel):
    def warmup(self, dtype: str, shape: tuple[int, ...], params: Mapping[str, int]) -> None:
        """Nothing to compile."""

    def __call__(self, x: Any, norm_weight: Any, q: Sequence[Any], k: Sequence[Any],
                 v: Sequence[Any], *, eps: float, group_size: int, bits: int = 4,
                 dtype: str = "float32") -> tuple[Any, Any, Any]:
        if bits != 4:
            raise ValueError(f"qkv4 takes 4-bit weights, not {bits}-bit")
        projections = [tuple(np.asarray(a) for a in p) for p in (q, k, v)]
        outs = QkvReference.apply(np.asarray(x), np.asarray(norm_weight), projections, eps,
                                  group_size)
        rq, rk, rv = (QmvSpec.rounded(out, dtype) for out in outs)
        return rq, rk, rv
