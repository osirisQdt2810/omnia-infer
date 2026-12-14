"""``Qmlp4Impl``: the abstract base of qmlp4's implementations.

    Qmlp4Impl  ``__call__(h, norm_weight, gate, up, down, *, eps, group_size, bits)``
"""

from __future__ import annotations

import abc
from typing import Any, Sequence

from omnia_kernels.core.impl import KernelImpl


class Qmlp4Impl(KernelImpl):
    @abc.abstractmethod
    def __call__(self, h: Any, norm_weight: Any, gate: Sequence[Any], up: Sequence[Any],
                 down: Sequence[Any], *, eps: float, group_size: int, bits: int = 4) -> Any:
        """``h + down(silu(gate(n)) * up(n))``, ``n = rms_norm(h, norm_weight, eps)``, for one
        row: ``h`` is ``(..., k)`` holding one row; ``gate`` and ``up`` are ``(w, scales,
        biases)`` with ``w`` ``(n, k / 8)``, ``down`` the same with ``w`` ``(k, n / 8)``; the
        result is ``(..., k)``."""
