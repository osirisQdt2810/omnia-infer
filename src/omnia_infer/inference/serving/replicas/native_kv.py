"""``NativeKvIndex``: a pool's KV block index (D25) in Rust (``omnia_infer_kv.KvIndex``, D43),
behind the same ``BlockIndex`` surface as the pure ``KvBlockIndex``, which stays the oracle and
the fallback: :meth:`NativeKvIndex.create` gives the native one when the module loads, else the
pure one. The native index never reads a clock: this adapter passes its own as ``now``. Keys
that keep their packed bytes (``PackedKeys``, a lane's) reach it as those bytes, unconverted.
"""

from __future__ import annotations

import collections
import time
from typing import Any, Callable, Collection, Optional

from omnia_infer.core.native import NativeKv
from omnia_infer.inference.engines.kv import PackedKeys
from omnia_infer.inference.serving.routing.kv_index import (
    BlockIndex,
    BlockSizes,
    Keys,
    KvBlockIndex,
    ReplicaBlocks,
)


def _packed(blocks: Keys) -> Keys:
    """``blocks`` as the native index reads them fastest: their bytes when they kept them."""
    return blocks.packed if type(blocks) is PackedKeys else blocks


class NativeKvIndex:
    """``BlockIndex`` over ``omnia_infer_kv.KvIndex``, bounded as ``KvBlockIndex`` is."""

    def __init__(self, native: Any, clock: Callable[[], float] = time.monotonic, *,
                 capacity: int = KvBlockIndex.capacity,
                 speculative_capacity: int = KvBlockIndex.speculative_capacity,
                 speculative_seconds: float = KvBlockIndex.speculative_seconds) -> None:
        """``native``: the ``omnia_infer_kv`` module; the bounds are ``KvBlockIndex``'s unless
        a test lowers them."""
        self._index = native.KvIndex(capacity, speculative_capacity, speculative_seconds)
        self._clock = clock
        self._sizes = BlockSizes()

    @classmethod
    def create(cls, clock: Callable[[], float] = time.monotonic) -> BlockIndex:
        """A pool's index: native when ``omnia_infer_kv`` loads, else ``KvBlockIndex``."""
        native = NativeKv.load()
        return cls(native, clock) if native is not None else KvBlockIndex(clock)

    def __len__(self) -> int:
        return len(self._index)

    def blocks(self, key: str) -> Optional[ReplicaBlocks]:
        """A copy of ``key``'s run as held now; None when unknown."""
        found = self._index.snapshot(key)
        if found is None:
            return None
        held, speculative, live, block_tokens = found
        return ReplicaBlocks(collections.OrderedDict(held), dict(speculative), live,
                             block_tokens)

    def reset(self, key: str, block_tokens: int) -> None:
        self._index.reset(key, block_tokens)

    def stored(self, key: str, blocks: Keys, medium: int, block_tokens: int = 0) -> None:
        self._index.stored(key, _packed(blocks), medium, block_tokens)

    def removed(self, key: str, blocks: Keys, medium: int) -> None:
        self._index.removed(key, _packed(blocks), medium)

    def cleared(self, key: str) -> None:
        self._index.cleared(key)

    def speculate(self, key: str, blocks: Keys) -> None:
        self._index.speculate(key, _packed(blocks), self._clock())

    def live(self, keys: Collection[str]) -> bool:
        return self._index.live(list(keys))

    def any_live(self) -> bool:
        return self._index.any_live()

    def stream(self, key: str) -> Optional[int]:
        return self._index.stream(key)

    def block_tokens(self, keys: Collection[str]) -> Optional[int]:
        return self._sizes.agreed([self._index.size_of(key) for key in keys])

    def run(self, key: str, blocks: Keys) -> tuple[int, float]:
        return self._index.run(key, _packed(blocks), self._clock())

    def retain(self, keys: Collection[str]) -> None:
        self._index.retain(list(keys))
