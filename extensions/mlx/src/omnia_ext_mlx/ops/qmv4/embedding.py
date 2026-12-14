"""The tied embedding qmv4's mlx binding swaps in: a quantised embedding whose ``as_linear`` (a
tied model's lm_head) runs qmv4 for one row (§6.12, D41).

    ExtQuantizedEmbedding  an ``mlx.nn.QuantizedEmbedding`` with the same weights and
                           parameters; ``as_linear`` of one row runs the dispatcher's kernel,
                           anything else (and every lookup) the stock path
"""

from __future__ import annotations

from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

from omnia_ext_mlx.ops.qmv4.layer import OP


class ExtQuantizedEmbedding(nn.QuantizedEmbedding):
    """Built from a loaded embedding: it takes its arrays (the same keys) and quantisation."""

    def __init__(self, inner: nn.QuantizedEmbedding, kernel: Any) -> None:
        nn.Module.__init__(self)
        self.group_size = inner.group_size
        self.bits = inner.bits
        self.mode = getattr(inner, "mode", "affine")
        self.num_embeddings = inner.num_embeddings
        self.dims = inner.dims
        for key, value in inner.items():
            self[key] = value
        self.freeze()
        self._dtype = self["scales"].dtype
        self._kernel = kernel

    @classmethod
    def wrap(cls, inner: Any, dispatcher: Any) -> Optional[ExtQuantizedEmbedding]:
        """``inner`` with a kernel for its lm_head row; None (keep it) for another kind of
        module or quantisation, or a shape the op's constraints reject (the dispatcher logs
        why)."""
        if not isinstance(inner, nn.QuantizedEmbedding) or isinstance(inner, cls):
            return None
        if getattr(inner, "mode", "affine") != "affine" or inner.get("biases") is None:
            return None
        dtype = str(inner["scales"].dtype).rsplit(".", 1)[-1]
        kernel = dispatcher.kernel(OP, dtype, (1, inner.num_embeddings, inner.dims),
                                   {"bits": inner.bits, "group_size": inner.group_size})
        return cls(inner, kernel) if kernel is not None else None

    def as_linear(self, x: mx.array) -> mx.array:
        if x.size != self.dims or x.dtype != self._dtype:
            return super().as_linear(x)
        return self._kernel(x, self["weight"], self["scales"], self["biases"],
                            group_size=self.group_size, bits=self.bits)
