"""qmlp4's reference, in numpy and float64: ``h + down(silu(gate(n)) * up(n))`` with
``n = rms_norm(h)``.

    MlpReference  ``rms_norm``, ``silu``, ``apply``
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from omnia_ext.kernels.ops.qmv4.reference import QmvReference

#: ``(w, scales, biases)`` of one 4-bit matrix.
Quantised = Sequence[np.ndarray]


class MlpReference:
    @staticmethod
    def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
        """Each row of ``x`` over its root mean square, times ``weight``."""
        x64 = np.asarray(x, dtype=np.float64)
        inv = 1.0 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + eps)
        return x64 * inv * np.asarray(weight, dtype=np.float64)

    @staticmethod
    def silu(x: np.ndarray) -> np.ndarray:
        return x / (1.0 + np.exp(-x))

    @classmethod
    def apply(cls, h: np.ndarray, norm_weight: np.ndarray, gate: Quantised, up: Quantised,
              down: Quantised, eps: float, group_size: int) -> np.ndarray:
        """``(m, k)`` -> ``(m, k)``."""
        n = cls.rms_norm(h, norm_weight, eps)
        act = (cls.silu(QmvReference.matvec(n, *gate, group_size))
               * QmvReference.matvec(n, *up, group_size))
        return np.asarray(h, dtype=np.float64) + QmvReference.matvec(act, *down, group_size)
