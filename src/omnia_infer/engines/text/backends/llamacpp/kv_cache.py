"""How much memory llama.cpp's KV cache takes for a window, from the model's GGUF metadata.

    BYTES_PER_ELEMENT  each cache type's (``-ctk``/``-ctv``) bytes per cached element
    AttentionLayer  one layer's cached key and value widths, and its sliding window (0: none)
    KvCacheLayout   every layer of one model; ``from_header``, ``bytes_for``

A global layer caches every token of the window. A sliding-window (SWA) layer caches only its
window, plus one micro-batch being decoded, in each slot; a unified cache (``-kvu``) holds that
once for every slot. With ``parallel`` slots and no unified cache, ``ctx_size`` is shared out
equally among them.
"""

from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from omnia_infer.engines.text.backends.llamacpp.gguf_header import GgufHeader

#: Bytes per cached element: f16 two; q8_0 and q4_0 keep 32 values in a block of 34 and 18 bytes.
BYTES_PER_ELEMENT = {"f16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32}
#: llama.cpp's default micro-batch (``-ub``): what an SWA layer holds beyond its window.
UBATCH = 512


@dataclasses.dataclass(frozen=True)
class AttentionLayer:
    kv_heads: int
    key_length: int
    value_length: int
    #: Its sliding window in tokens; 0 for a global layer, which sees the whole window.
    window: int = 0

    @property
    def elements(self) -> int:
        """What one token of one slot takes in this layer's cache, keys and values together."""
        return self.kv_heads * (self.key_length + self.value_length)


@dataclasses.dataclass(frozen=True)
class KvCacheLayout:
    layers: tuple[AttentionLayer, ...]

    @classmethod
    def from_header(cls, header: "GgufHeader") -> Optional["KvCacheLayout"]:
        """The layout ``header`` describes; None when it lacks what the estimate needs (a layer
        count, its KV heads, and key/value widths or the embedding width they derive from)."""
        blocks = header.arch_value("block_count")
        if not _whole(blocks) or blocks < 1:
            return None
        kv_heads = _per_layer(header.arch_value("attention.head_count_kv"), blocks)
        key, value = cls._widths(header, "")
        if kv_heads is None or not key or not value:
            return None
        key_swa, value_swa = cls._widths(header, "_swa")
        window = header.arch_value("attention.sliding_window", 0)
        window = window if _whole(window) else 0
        swa = _swa_layers(header.arch_value("attention.sliding_window_pattern"), blocks, window)
        shared = header.arch_value("attention.shared_kv_layers", 0)
        own = blocks - (shared if _whole(shared) else 0)
        layers = tuple(
            AttentionLayer(kv_heads[i] if i < own else 0,
                           key_swa or key if swa[i] else key,
                           value_swa or value if swa[i] else value,
                           window if swa[i] else 0)
            for i in range(blocks))
        return cls(layers)

    @staticmethod
    def _widths(header: "GgufHeader", suffix: str) -> tuple[int, int]:
        """Key and value widths per head (``key_length<suffix>``), else the embedding width over
        the head count for the plain ones; 0 where unknown."""
        fallback = 0
        if not suffix:
            embedding = header.arch_value("embedding_length")
            heads = header.arch_value("attention.head_count")
            if _whole(embedding) and _whole(heads) and heads > 0:
                fallback = embedding // heads
        widths = []
        for name in ("key_length", "value_length"):
            width = header.arch_value(f"attention.{name}{suffix}")
            widths.append(width if _whole(width) else fallback)
        return widths[0], widths[1]

    def bytes_for(self, ctx_size: int, parallel: int = 1, *, unified: bool = False,
                  cache_type: str = "f16") -> int:
        """The cache of ``ctx_size`` tokens over ``parallel`` slots, in bytes.

        Raises:
            KeyError: ``cache_type`` is not one of :data:`BYTES_PER_ELEMENT`.
        """
        per_element = BYTES_PER_ELEMENT[cache_type]
        parallel = max(1, parallel)
        streams = 1 if unified else parallel
        per_stream = ctx_size // streams
        elements = 0
        for layer in self.layers:
            if not layer.window:
                cells = per_stream * streams
            elif unified:
                cells = min(ctx_size, layer.window * parallel + UBATCH)
            else:
                cells = streams * min(per_stream, layer.window + UBATCH)
            elements += layer.elements * cells
        return math.ceil(elements * per_element)


def _whole(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _per_layer(value: Any, blocks: int) -> Optional[list[int]]:
    """A scalar given for every layer, or one value per layer; None for anything else."""
    if _whole(value):
        return [value] * blocks
    if isinstance(value, list) and len(value) == blocks and all(_whole(v) for v in value):
        return list(value)
    return None


def _swa_layers(pattern: Any, blocks: int, window: int) -> list[bool]:
    """Which layers slide (llama.cpp's ``swa_layers``): the pattern's own per-layer flags, or,
    for a whole number ``n``, every layer but each ``n``-th (``n`` 0: every layer). With no
    window, or a window and no pattern, none: every layer is counted whole (never too little)."""
    if not window:
        return [False] * blocks
    if isinstance(pattern, list) and len(pattern) == blocks:
        return [bool(flag) for flag in pattern]
    if _whole(pattern):
        return [pattern == 0 or i % pattern < pattern - 1 for i in range(blocks)]
    return [False] * blocks
