"""``RustKvKeys``: the KV keys, index and keyer of the ``omnia-infer-kv`` wheel
(``native/rust/kv-keys``, D43), deciding exactly as ``PythonKvKeys``; and
``RustEngineKeyer``, its engine-hash map with the token ids handed over in one copy.

Token ids the wheel reads as Python would (a list, a tuple or an ``array('I')``, block sizes
below 2**32) go to it; any other sequence takes the Python path, which keys it the same.
"""

from __future__ import annotations

import array
from types import ModuleType
from typing import Any, ClassVar, Hashable, Optional, Sequence

from omnia_infer.core.kv_keys.chain import KeyChain
from omnia_infer.core.kv_keys.contract import KvKeys
from omnia_infer.core.kv_keys.pure import PythonKvKeys

_UINT32 = 2 ** 32


class RustEngineKeyer:
    """The wheel's ``EngineKeyer``; token ids passed as an ``array('I')`` when they all fit."""

    def __init__(self, native: Any) -> None:
        self._native = native

    def __len__(self) -> int:
        return len(self._native)

    def stored(self, hashes: Sequence[Hashable], parent: Optional[Hashable],
               tokens: Sequence[int], block_tokens: int) -> tuple[list[str], int]:
        if not hashes:
            return [], 0
        try:
            ids: Sequence[int] = array.array("I", tokens)
        except (OverflowError, TypeError):
            ids = tokens  # read one by one: the chain ends at the first id that is not a uint32
        return self._native.stored(hashes, parent, ids, block_tokens)

    def removed(self, hashes: Sequence[Hashable]) -> list[str]:
        return self._native.removed(hashes)


class RustKvKeys(KvKeys):
    """``omnia_infer_kv`` behind ``KvKeys``."""

    name: ClassVar[str] = "rust"
    reads_packed: ClassVar[bool] = True

    def __init__(self, module: ModuleType) -> None:
        """``module``: the imported ``omnia_infer_kv``."""
        self._module = module
        self._python = PythonKvKeys()

    def keys_of(self, model: str, block_tokens: int, tokens: Sequence[int],
                max_blocks: int) -> tuple[int, ...]:
        if block_tokens <= 0:
            return ()
        if not self._reads(block_tokens, tokens):
            return self._python.keys_of(model, block_tokens, tokens, max_blocks)
        return self._module.keys_of(KeyChain.model_bytes(model), block_tokens, tokens,
                                    max_blocks)

    def packed_of(self, model: str, block_tokens: int, tokens: Sequence[int],
                  max_blocks: int) -> bytes:
        if block_tokens <= 0 or not self._reads(block_tokens, tokens):
            return self._python.packed_of(model, block_tokens, tokens, max_blocks)
        return self._module.packed_of(KeyChain.model_bytes(model), block_tokens, tokens,
                                      max_blocks)

    def index(self, capacity: int, speculative_capacity: int, speculative_seconds: float) -> Any:
        return self._module.KvIndex(capacity, speculative_capacity, speculative_seconds)

    def engine_keyer(self, model: str, capacity: int) -> RustEngineKeyer:
        return RustEngineKeyer(self._module.EngineKeyer(KeyChain.model_bytes(model), capacity))

    @staticmethod
    def _reads(block_tokens: int, tokens: Sequence[int]) -> bool:
        """Whether the wheel reads ``tokens`` exactly as the Python code does."""
        kind = type(tokens)
        return block_tokens < _UINT32 and (kind is list or kind is tuple or (
            kind is array.array and tokens.typecode == "I" and tokens.itemsize == 4))
