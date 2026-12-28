"""``FusedDecoderBlock``: a Qwen3 decoder layer whose decode step (one row) runs kernels' fused
ops; anything else (a prompt, a batch, no cache) runs mlx-lm's own layer (D41).

Its decode step follows mlx-lm 0.30.2's ``qwen3.TransformerBlock`` and ``Attention`` (the
loader patch that installs it is guarded by that version), with seven launches in place of 16
stock ops: qkv4 (the input norm, then q, k and v in one), qkrope (the q and k norms and RoPE),
the stock cache update and attention, qmvadd4 (o_proj and the residual), qmlp4 (the
post-attention norm, gate/up/SiLU x mul in one, then down and the residual). A part whose
binding is None runs stock. The default kernels agree with the stock ops to bf16 rounding; with
``exact`` (``qwen3.fused_decode``'s option) they are bit-identical, so greedy output is too.

    FusedDecoderBlock  ``wrap(block, dispatcher)`` -> the block or None
"""

from __future__ import annotations

from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import scaled_dot_product_attention
from mlx_lm.models.qwen3 import TransformerBlock

from omnia_ext.mlx.bindings.qkrope.binding import QkropeBinding
from omnia_ext.mlx.bindings.qkv4.binding import Qkv4Binding
from omnia_ext.mlx.bindings.qmlp4.binding import Qmlp4Binding
from omnia_ext.mlx.bindings.qmvadd4.binding import Qmvadd4Binding


class FusedDecoderBlock(TransformerBlock):
    """Built from a loaded layer: it takes the layer's own submodules (the same keys, so the
    model's parameter tree is unchanged) and its attributes."""

    def __init__(self, inner: TransformerBlock, qkv: Optional[Qkv4Binding],
                 qkrope: Optional[QkropeBinding], o_add: Optional[Qmvadd4Binding],
                 mlp: Optional[Qmlp4Binding]) -> None:
        nn.Module.__init__(self)
        for key, value in inner.items():
            self[key] = value
        self.num_attention_heads = inner.num_attention_heads
        self.hidden_size = inner.hidden_size
        self.args = inner.args
        self._qkv, self._qkrope, self._o_add, self._mlp = qkv, qkrope, o_add, mlp
        self._dtype = inner.input_layernorm.weight.dtype

    @classmethod
    def wrap(cls, block: Any, dispatcher: Any) -> Optional[FusedDecoderBlock]:
        """``block`` with the fused ops the dispatcher has kernels for; None (keep it) for
        anything but a Qwen3 layer, or when no part can be fused."""
        if type(block) is not TransformerBlock:
            return None
        attn, mlp = block.self_attn, block.mlp
        head_dim = attn.q_proj["weight"].shape[0] // attn.n_heads
        parts = (
            Qkv4Binding.build(block.input_layernorm, attn.q_proj, attn.k_proj, attn.v_proj,
                              dispatcher),
            QkropeBinding.build(attn.q_norm, attn.k_norm, attn.rope, attn.n_heads,
                                attn.n_kv_heads, head_dim, dispatcher),
            Qmvadd4Binding.build(attn.o_proj, dispatcher),
            Qmlp4Binding.build(block.post_attention_layernorm, mlp.gate_proj, mlp.up_proj,
                               mlp.down_proj, dispatcher))
        if all(part is None for part in parts):
            return None
        return cls(block, *parts)

    def __call__(self, x: mx.array, mask: Optional[mx.array] = None,
                 cache: Optional[Any] = None) -> mx.array:
        b, length, _ = x.shape
        if b * length != 1 or cache is None or x.dtype != self._dtype:
            return super().__call__(x, mask, cache)
        # mlx-lm's server runs even one stream through its batch generator: a BatchKVCache, whose
        # offset is a one-element array, and a mask the attention takes as it is.
        attn = self.self_attn
        if self._qkv is not None:
            queries, keys, values = self._qkv(x)
        else:
            normed = self.input_layernorm(x)
            queries, keys, values = attn.q_proj(normed), attn.k_proj(normed), attn.v_proj(normed)
        if self._qkrope is not None:
            queries, keys = self._qkrope(queries, keys, cache.offset)
        else:
            queries = attn.q_norm(queries.reshape(b, length, attn.n_heads, -1))
            keys = attn.k_norm(keys.reshape(b, length, attn.n_kv_heads, -1))
            queries = attn.rope(queries.transpose(0, 2, 1, 3), offset=cache.offset)
            keys = attn.rope(keys.transpose(0, 2, 1, 3), offset=cache.offset)
        values = values.reshape(b, length, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
        keys, values = cache.update_and_fetch(keys, values)
        out = scaled_dot_product_attention(queries, keys, values, cache=cache, scale=attn.scale,
                                           mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(b, length, -1)
        h = self._o_add(out, x) if self._o_add is not None else x + attn.o_proj(out)
        if self._mlp is not None:
            return self._mlp(h)
        return h + self.mlp(self.post_attention_layernorm(h))
