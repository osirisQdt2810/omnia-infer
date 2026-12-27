"""``Qkv4Binding``: kernels' qkv4 bound to an attention's input ``nn.RMSNorm`` and its q, k
and v quantised linears, for a model family's wiring to call (D41).

    Qkv4Binding  ``build(norm, q, k, v, dispatcher)`` -> the binding or None; ``(x)`` -> q, k, v
"""

from __future__ import annotations

from typing import Any, Callable, ClassVar, Optional

from omnia_ext.mlx.bindings.quantised import QuantisedLinear


class Qkv4Binding:
    OP: ClassVar[str] = "qkv4"

    def __init__(self, norm: Any, projections: tuple[QuantisedLinear, ...],
                 kernel: Callable[..., Any]) -> None:
        self._norm = norm
        self._projections = projections
        self._kernel = kernel

    @classmethod
    def build(cls, norm: Any, q: Any, k: Any, v: Any, dispatcher: Any) -> Optional[Qkv4Binding]:
        """None (the stock path runs) when ``norm`` is no ``nn.RMSNorm``, a projection is no
        4-bit affine linear, they differ in input or quantisation, k and v differ in width, or
        the dispatcher has no kernel for the shape (it logs why)."""
        import mlx.nn as nn

        views = tuple(QuantisedLinear.of(module) for module in (q, k, v))
        if not isinstance(norm, nn.RMSNorm) or None in views:
            return None
        vq, vk, vv = views
        if not vq.matches(vk, vv) or vk.n != vv.n:
            return None
        kernel = dispatcher.kernel(cls.OP, vq.dtype, (1, vq.n, vk.n, vq.k), vq.params)
        return cls(norm, views, kernel) if kernel is not None else None

    def __call__(self, x: Any) -> tuple[Any, Any, Any]:
        """q, k, v of ``norm(x)`` for one row."""
        first = self._projections[0]
        return self._kernel(x, self._norm.weight, *(p.arrays for p in self._projections),
                            eps=self._norm.eps, group_size=first.group_size, bits=first.bits)
