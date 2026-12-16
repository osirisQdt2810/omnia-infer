"""``QuantisedLinear``: what a fused op's binding reads from one of mlx's 4-bit quantised
linears (D41): its arrays and quantisation, or None when the fused ops cannot run it.

    QuantisedLinear  ``of(module)``; ``arrays`` (w, scales, biases), ``n``, ``k``,
                     ``group_size``, ``bits``, ``dtype``
"""

from __future__ import annotations

import dataclasses
from typing import Any, Optional

#: The bits in one element of a packed weight (mlx packs quantised weights into uint32).
PACKED_BITS = 32


@dataclasses.dataclass(frozen=True)
class QuantisedLinear:
    #: ``(w, scales, biases)``: the layer's own arrays (nothing is copied).
    arrays: tuple[Any, Any, Any]
    #: Output rows and input columns.
    n: int
    k: int
    group_size: int
    bits: int
    #: The scales' dtype name (the activations'): ``"bfloat16"``.
    dtype: str

    @classmethod
    def of(cls, module: Any) -> Optional[QuantisedLinear]:
        """``module``'s view; None for anything but an affine 4-bit ``nn.QuantizedLinear``
        with biases and no additive bias (the fused ops add none)."""
        import mlx.nn as nn

        if not isinstance(module, nn.QuantizedLinear) or "bias" in module:
            return None
        if getattr(module, "mode", "affine") != "affine" or module.get("biases") is None:
            return None
        if module.bits != 4:
            return None
        w, scales, biases = module["weight"], module["scales"], module["biases"]
        return cls((w, scales, biases), w.shape[0], w.shape[1] * PACKED_BITS // module.bits,
                   module.group_size, module.bits, str(scales.dtype).rsplit(".", 1)[-1])

    @property
    def params(self) -> dict[str, int]:
        """The dispatcher's parameters for it."""
        return {"bits": self.bits, "group_size": self.group_size}

    def matches(self, *others: QuantisedLinear) -> bool:
        """Whether ``others`` share its input width, quantisation and dtype (one fused call)."""
        return all((o.k, o.group_size, o.bits, o.dtype)
                   == (self.k, self.group_size, self.bits, self.dtype) for o in others)
