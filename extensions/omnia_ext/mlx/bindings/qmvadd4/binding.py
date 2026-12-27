"""``Qmvadd4Binding``: kernels' qmvadd4 bound to one of mlx's quantised linears (an attention's
output projection), for a model family's wiring to call (D41).

    Qmvadd4Binding  ``build(linear, dispatcher)`` -> the binding or None; ``(x, residual)``
"""

from __future__ import annotations

from typing import Any, Callable, ClassVar, Optional

from omnia_ext.mlx.bindings.quantised import QuantisedLinear


class Qmvadd4Binding:
    OP: ClassVar[str] = "qmvadd4"

    def __init__(self, linear: QuantisedLinear, kernel: Callable[..., Any]) -> None:
        self._linear = linear
        self._kernel = kernel

    @classmethod
    def build(cls, module: Any, dispatcher: Any) -> Optional[Qmvadd4Binding]:
        """None (the stock path runs) when ``module`` is no 4-bit affine linear or the
        dispatcher has no kernel for its shape (it logs why)."""
        linear = QuantisedLinear.of(module)
        if linear is None:
            return None
        kernel = dispatcher.kernel(cls.OP, linear.dtype, (1, linear.n, linear.k),
                                   linear.params)
        return cls(linear, kernel) if kernel is not None else None

    def __call__(self, x: Any, residual: Any) -> Any:
        """``residual + linear(x)`` for one row."""
        return self._kernel(x, *self._linear.arrays, residual,
                            group_size=self._linear.group_size, bits=self._linear.bits)
