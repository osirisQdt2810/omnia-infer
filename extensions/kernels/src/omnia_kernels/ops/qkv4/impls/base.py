"""``Qkv4Impl``: the abstract base of qkv4's implementations.

    Qkv4Impl  ``__call__(x, norm_weight, q, k, v, *, eps, group_size, bits)``
"""

from __future__ import annotations

import abc
from typing import Any, Sequence

from omnia_kernels.core.impl import KernelImpl


class Qkv4Impl(KernelImpl):
    @abc.abstractmethod
    def __call__(self, x: Any, norm_weight: Any, q: Sequence[Any], k: Sequence[Any],
                 v: Sequence[Any], *, eps: float, group_size: int,
                 bits: int = 4) -> tuple[Any, Any, Any]:
        """The q, k and v rows of ``n = rms_norm(x, norm_weight, eps)``: ``x`` is ``(..., k)``
        holding one row; ``q``, ``k`` and ``v`` are ``(w, scales, biases)``, ``w`` ``(n_i, k /
        8)``; the results are ``(..., n_i)``."""
