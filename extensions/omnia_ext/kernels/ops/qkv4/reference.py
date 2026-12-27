"""qkv4's reference, in numpy and float64: the norm (qmlp4's reference), then each projection
(qmv4's).

    QkvReference  ``apply``
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from omnia_ext.kernels.ops.qmlp4.reference import MlpReference, Quantised
from omnia_ext.kernels.ops.qmv4.reference import QmvReference


class QkvReference:
    @staticmethod
    def apply(x: np.ndarray, norm_weight: np.ndarray, projections: Sequence[Quantised],
              eps: float, group_size: int) -> tuple[np.ndarray, ...]:
        """``(m, k)`` -> one ``(m, n_i)`` per projection."""
        n = MlpReference.rms_norm(x, norm_weight, eps)
        return tuple(QmvReference.matvec(n, *p, group_size) for p in projections)
