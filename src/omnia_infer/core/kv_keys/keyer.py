"""``PythonEngineKeyer``: one run's map from its engine's block hashes to omnia keys, omnia-
infer's own implementation and the oracle (D25), oldest first and capped (FIFO). A removal does
not prune it, so a later chain still finds its parent."""

from __future__ import annotations

import collections
from typing import Hashable, Optional, Sequence

from omnia_infer.core.kv_keys.chain import KeyChain


class PythonEngineKeyer:
    """Hashes -> keys for one run of ``model``, at most ``capacity`` of them."""

    def __init__(self, model: str, capacity: int) -> None:
        self.model = model
        self.capacity = capacity
        self._keys: collections.OrderedDict[Hashable, int] = collections.OrderedDict()
        self._seeds: dict[int, int] = {}

    def __len__(self) -> int:
        return len(self._keys)

    def stored(self, hashes: Sequence[Hashable], parent: Optional[Hashable],
               tokens: Sequence[int], block_tokens: int) -> tuple[list[str], int]:
        """``(keys as 16 hex digits, blocks dropped)`` for one stored event of
        ``len(hashes)`` whole blocks of ``block_tokens`` (positive) tokens: all dropped when
        ``parent`` was never keyed, and from the first block holding an id that is not a uint32
        on."""
        count, size = len(hashes), block_tokens
        if parent is None:
            start: Optional[int] = self._seeds.get(size)
            if start is None:
                start = self._seeds[size] = KeyChain.seed(self.model, size)
        else:
            start = self._keys.get(parent)
        if start is None:
            return [], count
        keys: list[str] = []
        for index, engine_hash in enumerate(hashes):
            try:
                start = KeyChain.chain(start, tokens[index * size:(index + 1) * size])
            except ValueError:
                return keys, count - index
            self._remember(engine_hash, start)
            keys.append(f"{start:016x}")
        return keys, 0

    def removed(self, hashes: Sequence[Hashable]) -> list[str]:
        """The keys (16 hex digits) of the hashes ever keyed, in order."""
        return [f"{self._keys[h]:016x}" for h in hashes if h in self._keys]

    def _remember(self, engine_hash: Hashable, key: int) -> None:
        self._keys[engine_hash] = key
        self._keys.move_to_end(engine_hash)
        while len(self._keys) > self.capacity:
            self._keys.popitem(last=False)
