"""qmvadd4's reference, in numpy: ``r + x @ dequantize(w).T`` in float64 (qmv4's reference for
the product).

    QmvaddReference  ``apply``
"""

from __future__ import annotations

import numpy as np

from omnia_ext.kernels.ops.qmv4.reference import QmvReference


class QmvaddReference:
    @staticmethod
    def apply(x: np.ndarray, w: np.ndarray, scales: np.ndarray, biases: np.ndarray,
              residual: np.ndarray, group_size: int) -> np.ndarray:
        """``(m, k)`` by ``(n, k)`` plus ``(m, n)`` -> ``(m, n)``."""
        return np.asarray(residual, dtype=np.float64) + QmvReference.matvec(
            x, w, scales, biases, group_size)
