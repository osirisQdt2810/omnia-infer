"""``QkropeBinding``: kernels' qkrope bound to an attention's per-head ``nn.RMSNorm`` of q and
of k and its ``nn.RoPE``, for a model family's wiring to call (D41).

    QkropeBinding  ``build(q_norm, k_norm, rope, heads, kv_heads, head_dim, dispatcher)`` -> the
                   binding or None; ``(q, k, offset)`` -> the rotated q and k, heads first
"""

from __future__ import annotations

from typing import Any, Callable, ClassVar, Optional


class QkropeBinding:
    OP: ClassVar[str] = "qkrope"
    #: The last position asked for, as the scalar array the kernel reads (one per decode step,
    #: shared by every layer).
    _position: ClassVar[tuple[int, Any]] = (-1, None)

    def __init__(self, q_norm: Any, k_norm: Any, rope: Any, head_dim: int,
                 kernel: Callable[..., Any]) -> None:
        self._q_norm = q_norm
        self._k_norm = k_norm
        self._rope = rope
        self._d = head_dim
        self._kernel = kernel

    @classmethod
    def build(cls, q_norm: Any, k_norm: Any, rope: Any, heads: int, kv_heads: int,
              head_dim: int, dispatcher: Any) -> Optional[QkropeBinding]:
        """None (the stock path runs) for norms that are not ``nn.RMSNorm`` with one eps and
        dtype, a RoPE that is not mlx's own non-traditional one over the whole head (a scaled
        variant, Llama 3's, ...), or no kernel for the shape (the dispatcher logs why)."""
        import mlx.nn as nn

        if not (isinstance(q_norm, nn.RMSNorm) and isinstance(k_norm, nn.RMSNorm)):
            return None
        if q_norm.eps != k_norm.eps or q_norm.weight.dtype != k_norm.weight.dtype:
            return None
        if type(rope) is not nn.RoPE or rope.traditional or rope.dims != head_dim:
            return None
        dtype = str(q_norm.weight.dtype).rsplit(".", 1)[-1]
        kernel = dispatcher.kernel(cls.OP, dtype, (1, heads, kv_heads, head_dim), {})
        return cls(q_norm, k_norm, rope, head_dim, kernel) if kernel is not None else None

    def __call__(self, q: Any, k: Any, offset: Any) -> tuple[Any, Any]:
        """q and k of one row (``(1, 1, heads * d)``), normalised and rotated at ``offset`` (a
        cache's: an int, or a batch cache's one-element array): ``(1, heads, 1, d)`` each."""
        return self._kernel(q, k, self._q_norm.weight, self._k_norm.weight,
                            self.position(offset), eps=self._q_norm.eps, base=self._rope.base,
                            scale=self._rope.scale, d=self._d)

    @classmethod
    def position(cls, offset: Any) -> Any:
        """``offset`` as a scalar int32 array: an int's made once per new value; a batch
        cache's one-element array (mlx-lm's server batches even one stream) reshaped."""
        if not isinstance(offset, int):
            import mlx.core as mx

            return offset.reshape(()).astype(mx.int32)
        last, array = cls._position
        if last != offset or array is None:
            import mlx.core as mx

            array = mx.array(offset, dtype=mx.int32)
            cls._position = (offset, array)
        return array
