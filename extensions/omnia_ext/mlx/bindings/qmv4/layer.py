"""The layer qmv4's mlx binding swaps in: a quantised linear whose decode step runs qmv4 from
``omnia_ext.kernels`` (§6.12, D41).

    ExtQuantizedLinear  an ``mlx.nn.QuantizedLinear`` with the same weights and parameters; one
                        row (M == 1) runs the dispatcher's kernel, anything else the stock path
"""

from __future__ import annotations

from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

#: The op a quantised linear's decode step is.
OP = "qmv4"


class ExtQuantizedLinear(nn.QuantizedLinear):
    """Built from a loaded layer, never from shapes: it takes the layer's own arrays (the same
    keys, so the model's parameter tree is unchanged) and its quantisation."""

    def __init__(self, inner: nn.QuantizedLinear, dispatcher: Any) -> None:
        nn.Module.__init__(self)
        self.group_size = inner.group_size
        self.bits = inner.bits
        self.mode = getattr(inner, "mode", "affine")
        for key, value in inner.items():
            self[key] = value
        self.freeze()
        _m, _n, self._k = self.shape
        self._dtype = self["scales"].dtype
        self._kernel = dispatcher.kernel(OP, self.dtype_name, self.shape,
                                         {"bits": self.bits, "group_size": self.group_size})

    @classmethod
    def wrap(cls, inner: Any, dispatcher: Any) -> Optional[ExtQuantizedLinear]:
        """``inner`` as an extension layer when the dispatcher has a kernel for it; None (keep
        the stock layer) for another quantisation mode, a layer without biases, or a shape or
        quantisation the op's constraints reject (the dispatcher logs why)."""
        if not isinstance(inner, nn.QuantizedLinear) or isinstance(inner, cls):
            return None
        if getattr(inner, "mode", "affine") != "affine" or inner.get("biases") is None:
            return None
        layer = cls(inner, dispatcher)
        return layer if layer._kernel is not None else None

    @property
    def shape(self) -> tuple[int, int, int]:
        """``(m, n, k)`` of one decode row: ``(1, output dims, input dims)``."""
        out_dims, packed = self["weight"].shape
        return 1, out_dims, packed * 32 // self.bits

    @property
    def dtype_name(self) -> str:
        return str(self["scales"].dtype).rsplit(".", 1)[-1]

    def __call__(self, x: mx.array) -> mx.array:
        # One row holds exactly k values; checked cheaply, since a decode step makes 252 calls.
        if (x.size != self._k or x.shape[-1] != self._k or x.dtype != self._dtype
                or self._kernel is None):
            return super().__call__(x)
        y = self._kernel(x, self["weight"], self["scales"], self["biases"],
                         group_size=self.group_size, bits=self.bits)
        if "bias" in self:
            y = y + self["bias"]
        return y
