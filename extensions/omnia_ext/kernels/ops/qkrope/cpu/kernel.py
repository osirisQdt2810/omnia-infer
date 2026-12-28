"""qkrope on the CPU: the reference, rounded to the activations' dtype (what CI checks the
harness with on every host, §6.12; not a fast path).

    CpuQkrope  ``warmup`` (nothing to build) and ``__call__`` on numpy arrays
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from omnia_ext.kernels.ops.qkrope.base import QkropeKernel
from omnia_ext.kernels.ops.qkrope.reference import RopeReference
from omnia_ext.kernels.ops.qmv4.spec import QmvSpec


class CpuQkrope(QkropeKernel):
    def warmup(self, dtype: str, shape: tuple[int, ...], params: Mapping[str, int]) -> None:
        """Nothing to compile."""

    def __call__(self, q: Any, k: Any, q_weight: Any, k_weight: Any, offset: Any, *,
                 eps: float, base: float, scale: float, d: int,
                 dtype: str = "float32") -> tuple[Any, Any]:
        rq, rk = RopeReference.apply(np.asarray(q), np.asarray(k), np.asarray(q_weight),
                                     np.asarray(k_weight), int(offset), eps, base, scale, d)
        return QmvSpec.rounded(rq, dtype), QmvSpec.rounded(rk, dtype)
