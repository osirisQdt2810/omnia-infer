"""``PythonKvKeys``: the KV keys, index and keyer as omnia-infer's own Python code: the oracle,
and what runs wherever the ``omnia-infer-kv`` wheel does not (D43)."""

from __future__ import annotations

import struct
from typing import ClassVar, Sequence

from omnia_infer.core.kv_keys.chain import KeyChain
from omnia_infer.core.kv_keys.contract import KvKeys
from omnia_infer.core.kv_keys.pure.index import PythonIndex
from omnia_infer.core.kv_keys.pure.keyer import PythonEngineKeyer


class PythonKvKeys(KvKeys):
    """``KeyChain``, ``PythonIndex`` and ``PythonEngineKeyer`` behind ``KvKeys``."""

    name: ClassVar[str] = "python"
    reads_packed: ClassVar[bool] = False

    def keys_of(self, model: str, block_tokens: int, tokens: Sequence[int],
                max_blocks: int) -> tuple[int, ...]:
        return KeyChain.of(model, block_tokens, tokens, max_blocks)

    def packed_of(self, model: str, block_tokens: int, tokens: Sequence[int],
                  max_blocks: int) -> bytes:
        keys = self.keys_of(model, block_tokens, tokens, max_blocks)
        return struct.pack(f">{len(keys)}Q", *keys)

    def index(self, capacity: int, speculative_capacity: int,
              speculative_seconds: float) -> PythonIndex:
        return PythonIndex(capacity, speculative_capacity, speculative_seconds)

    def engine_keyer(self, model: str, capacity: int) -> PythonEngineKeyer:
        return PythonEngineKeyer(model, capacity)
