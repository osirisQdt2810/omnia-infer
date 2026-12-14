"""``Qmvadd4Impl``: the abstract base of qmvadd4's implementations.

    Qmvadd4Impl  ``__call__(x, w, scales, biases, residual, *, group_size, bits)``
"""

from __future__ import annotations

import abc
from typing import Any

from omnia_kernels.core.impl import KernelImpl


class Qmvadd4Impl(KernelImpl):
    @abc.abstractmethod
    def __call__(self, x: Any, w: Any, scales: Any, biases: Any, residual: Any, *,
                 group_size: int, bits: int = 4) -> Any:
        """``residual + x @ dequantize(w).T`` for one row: ``x`` is ``(..., k)`` holding one
        row, ``w`` ``(n, k / 8)`` uint32, ``scales`` and ``biases`` ``(n, k / group_size)``,
        ``residual`` ``(..., n)``; the result is ``(..., n)``."""
