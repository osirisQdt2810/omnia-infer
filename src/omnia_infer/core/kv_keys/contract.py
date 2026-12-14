"""``KvKeys``: the one contract in front of the KV block keys, the prefix index and an agent's
engine-hash map (D25, D43), and the shapes of the two objects it makes.

Holds: ``KvIndexCore`` (one pool's index, told the time by its caller), ``EngineKeyerCore`` (one
run's engine hashes -> omnia keys) and ``KvKeys`` (the ABC each implementation subclasses:
``PythonKvKeys``, omnia-infer's own code and the oracle; ``RustKvKeys``, the ``omnia-infer-kv``
wheel). Callers reach an implementation only through ``KvKeysSelector``.
"""

from __future__ import annotations

import abc
from typing import Any, ClassVar, Hashable, Optional, Protocol, Sequence


class KvIndexCore(Protocol):
    """One pool's runs and what each holds. Never reads a clock: ``now`` is given. Keys are
    ints, or bytes of 8 big-endian bytes each."""

    def __len__(self) -> int: ...

    def reset(self, key: str, block_tokens: int) -> None: ...

    def stored(self, key: str, blocks: Any, medium: int, block_tokens: int = 0) -> None: ...

    def removed(self, key: str, blocks: Any, medium: int) -> None: ...

    def cleared(self, key: str) -> None: ...

    def speculate(self, key: str, blocks: Any, now: float) -> None: ...

    def run(self, key: str, blocks: Any, now: float) -> tuple[int, float]: ...

    def live(self, keys: list[str]) -> bool: ...

    def any_live(self) -> bool: ...

    def stream(self, key: str) -> Optional[int]: ...

    def size_of(self, key: str) -> int: ...

    def retain(self, keys: list[str]) -> None: ...

    def snapshot(self, key: str) -> Optional[tuple[list, list, bool, int]]: ...


class EngineKeyerCore(Protocol):
    """One run's engine block hashes -> omnia keys, oldest first and capped."""

    def __len__(self) -> int: ...

    def stored(self, hashes: Sequence[Hashable], parent: Optional[Hashable],
               tokens: Sequence[int], block_tokens: int) -> tuple[list[str], int]: ...

    def removed(self, hashes: Sequence[Hashable]) -> list[str]: ...


class KvKeys(abc.ABC):
    """The KV keys, index and keyer of one implementation; every one decides exactly as
    ``PythonKvKeys`` does."""

    #: ``python`` or ``rust``: what ``OMNIA_INFER_KV_KEYS`` and the metric call it.
    name: ClassVar[str] = ""
    #: Whether its index reads packed keys (``PackedKeys.packed``) faster than the ints.
    reads_packed: ClassVar[bool] = False

    @abc.abstractmethod
    def keys_of(self, model: str, block_tokens: int, tokens: Sequence[int],
                max_blocks: int) -> tuple[int, ...]:
        """The keys of ``tokens``' leading full blocks, at most ``max_blocks``; the chain ends
        before a block holding an id that is not a uint32 (or a bool)."""

    @abc.abstractmethod
    def packed_of(self, model: str, block_tokens: int, tokens: Sequence[int],
                  max_blocks: int) -> bytes:
        """:meth:`keys_of` as 8 big-endian bytes a key."""

    @abc.abstractmethod
    def index(self, capacity: int, speculative_capacity: int,
              speculative_seconds: float) -> KvIndexCore:
        """A pool's empty index with these bounds."""

    @abc.abstractmethod
    def engine_keyer(self, model: str, capacity: int) -> EngineKeyerCore:
        """One run's empty engine-hash map, holding at most ``capacity`` hashes."""
