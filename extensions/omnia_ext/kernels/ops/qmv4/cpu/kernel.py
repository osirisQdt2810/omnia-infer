"""qmv4 on the CPU: the reference itself, rounded to the activations' dtype. It is what CI
checks the harness with on every host (§6.12), not a fast path.

    CpuQmv4  ``warmup`` (nothing to build) and ``__call__`` on numpy arrays
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from omnia_ext.kernels.ops.qmv4.base import Qmv4Kernel
from omnia_ext.kernels.ops.qmv4.reference import QmvReference
from omnia_ext.kernels.ops.qmv4.spec import QmvSpec


class CpuQmv4(Qmv4Kernel):
    def warmup(self, dtype: str, shape: tuple[int, ...], params: Mapping[str, int]) -> None:
        """Nothing to compile."""

    def __call__(self, x: Any, w: Any, scales: Any, biases: Any, *, group_size: int,
                 bits: int = 4, dtype: str = "float32") -> np.ndarray:
        """``x @ dequantize(w).T`` as float32 values rounded to ``dtype``."""
        if bits != 4:
            raise ValueError(f"qmv4 takes 4-bit weights, not {bits}-bit")
        out = QmvReference.matvec(np.asarray(x), np.asarray(w), np.asarray(scales),
                                  np.asarray(biases), group_size)
        return QmvSpec.rounded(out, dtype)
