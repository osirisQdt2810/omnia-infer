"""qmv4's reference, in numpy: dequantise, then multiply (§6.12: the reference runs on the CPU,
so CI without a GPU still checks the harness).

    QmvReference  ``pack``/``unpack`` MLX's 4-bit layout, ``dequantize``, ``matvec``

MLX's affine layout: eight 4-bit values per uint32, the first in the lowest bits; one scale and
one bias per ``group_size`` values along a row; ``w = scale * q + bias``.
"""

from __future__ import annotations

import numpy as np


class QmvReference:
    BITS = 4
    PER_WORD = 32 // BITS
    #: Rows dequantised at a time: an lm_head's full float64 matrix would take gigabytes.
    CHUNK_ROWS = 4096

    @classmethod
    def unpack(cls, w: np.ndarray) -> np.ndarray:
        """``(n, k / 8)`` uint32 words as their ``(n, k)`` 4-bit values (uint8)."""
        shifts = np.arange(cls.PER_WORD, dtype=np.uint32) * cls.BITS
        values = (w[..., None] >> shifts) & np.uint32(0xF)
        return values.reshape(w.shape[0], -1).astype(np.uint8)

    @classmethod
    def pack(cls, q: np.ndarray) -> np.ndarray:
        """``(n, k)`` 4-bit values as ``(n, k / 8)`` uint32 words: :meth:`unpack`'s inverse."""
        n, k = q.shape
        shifts = np.arange(cls.PER_WORD, dtype=np.uint32) * cls.BITS
        grouped = q.astype(np.uint32).reshape(n, k // cls.PER_WORD, cls.PER_WORD)
        return np.bitwise_or.reduce(grouped << shifts, axis=-1).astype(np.uint32)

    @classmethod
    def dequantize(cls, w: np.ndarray, scales: np.ndarray, biases: np.ndarray,
                   group_size: int) -> np.ndarray:
        """The ``(n, k)`` float64 weights ``w`` stands for."""
        q = cls.unpack(w).astype(np.float64)
        n, k = q.shape
        grouped = q.reshape(n, k // group_size, group_size)
        weights = (scales.astype(np.float64)[..., None] * grouped
                   + biases.astype(np.float64)[..., None])
        return weights.reshape(n, k)

    @classmethod
    def matvec(cls, x: np.ndarray, w: np.ndarray, scales: np.ndarray, biases: np.ndarray,
               group_size: int) -> np.ndarray:
        """``x @ dequantize(w).T`` in float64: ``(m, k)`` by ``(n, k)`` -> ``(m, n)``."""
        x64 = np.asarray(x, dtype=np.float64)
        out = np.empty((x64.shape[0], w.shape[0]), dtype=np.float64)
        for start in range(0, w.shape[0], cls.CHUNK_ROWS):
            end = start + cls.CHUNK_ROWS
            weights = cls.dequantize(w[start:end], scales[start:end], biases[start:end],
                                     group_size)
            out[:, start:end] = x64 @ weights.T
        return out
