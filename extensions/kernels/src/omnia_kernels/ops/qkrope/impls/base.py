"""``QkropeImpl``: the abstract base of qkrope's implementations.

    QkropeImpl  ``__call__(q, k, q_weight, k_weight, offset, *, eps, base, scale, d)``
"""

from __future__ import annotations

import abc
from typing import Any

from omnia_kernels.core.impl import KernelImpl


class QkropeImpl(KernelImpl):
    @abc.abstractmethod
    def __call__(self, q: Any, k: Any, q_weight: Any, k_weight: Any, offset: Any, *,
                 eps: float, base: float, scale: float, d: int) -> tuple[Any, Any]:
        """Each head of ``q`` (``(..., hq * d)``, one row) and ``k`` normalised with its
        weight (``(d,)``) and rotated at ``offset`` (the row's position; a scalar int32 array
        on a GPU, so a new position builds nothing); the results are ``(1, hq, 1, d)`` and
        ``(1, hk, 1, d)``."""
