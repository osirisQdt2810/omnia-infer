"""``Qmlp4Binding``: kernels' qmlp4 bound to a block's post-attention ``nn.RMSNorm`` and its
MLP's gate, up and down quantised linears, for a model family's wiring to call (D41).

    Qmlp4Binding  ``build(norm, gate, up, down, dispatcher)`` -> the binding or None; ``(h)`` ->
                  ``h + mlp(norm(h))``
"""

from __future__ import annotations

from typing import Any, Callable, ClassVar, Optional

from omnia_ext.mlx.bindings.quantised import QuantisedLinear


class Qmlp4Binding:
    OP: ClassVar[str] = "qmlp4"

    def __init__(self, norm: Any, matrices: tuple[QuantisedLinear, ...],
                 kernel: Callable[..., Any]) -> None:
        self._norm = norm
        self._matrices = matrices
        self._kernel = kernel

    @classmethod
    def build(cls, norm: Any, gate: Any, up: Any, down: Any,
              dispatcher: Any) -> Optional[Qmlp4Binding]:
        """None (the stock path runs) when ``norm`` is no ``nn.RMSNorm``, a projection is no
        4-bit affine linear, the shapes do not chain (gate and up ``(n, k)``, down ``(k, n)``)
        or share a quantisation, or the dispatcher has no kernel (it logs why)."""
        import mlx.nn as nn

        views = tuple(QuantisedLinear.of(module) for module in (gate, up, down))
        if not isinstance(norm, nn.RMSNorm) or None in views:
            return None
        vg, vu, vd = views
        if not vg.matches(vu) or vu.n != vg.n or (vd.n, vd.k) != (vg.k, vg.n):
            return None
        if (vd.group_size, vd.bits, vd.dtype) != (vg.group_size, vg.bits, vg.dtype):
            return None
        kernel = dispatcher.kernel(cls.OP, vg.dtype, (1, vg.n, vg.k), vg.params)
        return cls(norm, views, kernel) if kernel is not None else None

    def __call__(self, h: Any) -> Any:
        """``h + down(silu(gate(n)) * up(n))``, ``n = norm(h)``, for one row."""
        first = self._matrices[0]
        return self._kernel(h, self._norm.weight, *(m.arrays for m in self._matrices),
                            eps=self._norm.eps, group_size=first.group_size, bits=first.bits)
