"""qmvadd4 on the CPU: the reference, rounded to the activations' dtype (what CI checks the
harness with on every host, §6.12; not a fast path).

    CpuQmvadd4  ``warmup`` (nothing to build) and ``__call__`` on numpy arrays
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from omnia_ext.kernels.ops.qmv4.spec import QmvSpec
from omnia_ext.kernels.ops.qmvadd4.base import Qmvadd4Kernel
from omnia_ext.kernels.ops.qmvadd4.reference import QmvaddReference


class CpuQmvadd4(Qmvadd4Kernel):
    def warmup(self, dtype: str, shape: tuple[int, ...], params: Mapping[str, int]) -> None:
        """Nothing to compile."""

    def __call__(self, x: Any, w: Any, scales: Any, biases: Any, residual: Any, *,
                 group_size: int, bits: int = 4, dtype: str = "float32") -> np.ndarray:
        if bits != 4:
            raise ValueError(f"qmvadd4 takes 4-bit weights, not {bits}-bit")
        out = QmvaddReference.apply(np.asarray(x), np.asarray(w), np.asarray(scales),
                                    np.asarray(biases), np.asarray(residual), group_size)
        return QmvSpec.rounded(out, dtype)
