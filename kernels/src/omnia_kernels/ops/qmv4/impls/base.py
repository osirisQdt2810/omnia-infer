"""``Qmv4Impl``: the abstract base of qmv4's implementations (one subclass per backend).

    Qmv4Impl  ``__call__(x, w, scales, biases, *, group_size, bits)`` and ``warmup``
"""

from __future__ import annotations

import abc
from typing import Any

from omnia_kernels.core.impl import KernelImpl


class Qmv4Impl(KernelImpl):
    @abc.abstractmethod
    def __call__(self, x: Any, w: Any, scales: Any, biases: Any, *, group_size: int,
                 bits: int = 4) -> Any:
        """``x @ dequantize(w).T`` for one row: ``x`` is ``(..., k)`` holding one row, ``w``
        ``(n, k / 8)`` uint32 in MLX's affine layout, ``scales`` and ``biases``
        ``(n, k / group_size)``; the result is ``(..., n)``."""
