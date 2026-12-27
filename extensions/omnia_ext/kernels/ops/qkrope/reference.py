"""qkrope's reference, in numpy and float64: each head normalised (qmlp4's norm), then rotated.

    RopeReference  ``rope``, ``apply``
"""

from __future__ import annotations

import numpy as np

from omnia_ext.kernels.ops.qmlp4.reference import MlpReference


class RopeReference:
    @staticmethod
    def rope(heads: np.ndarray, position: float, base: float) -> np.ndarray:
        """``(..., d)`` heads rotated at ``position``: pair ``(i, i + d / 2)`` by
        ``position * base ** (-i / (d / 2))``."""
        half = heads.shape[-1] // 2
        theta = position * base ** (-np.arange(half) / half)
        cos, sin = np.cos(theta), np.sin(theta)
        x1, x2 = heads[..., :half], heads[..., half:]
        return np.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)

    @classmethod
    def apply(cls, q: np.ndarray, k: np.ndarray, q_weight: np.ndarray, k_weight: np.ndarray,
              offset: int, eps: float, base: float, scale: float,
              d: int) -> tuple[np.ndarray, np.ndarray]:
        """``(1, hq * d)`` and ``(1, hk * d)`` -> ``(1, hq, 1, d)`` and ``(1, hk, 1, d)``."""
        out = []
        for x, weight in ((q, q_weight), (k, k_weight)):
            heads = MlpReference.rms_norm(np.asarray(x).reshape(-1, d), weight, eps)
            out.append(cls.rope(heads, offset * scale, base).reshape(1, -1, 1, d))
        return out[0], out[1]
