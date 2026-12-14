"""What each replica run's engine holds in its prefix cache, read from its own KV events (§6.6,
D25): the precise index the ``prefix`` scorer reads when every candidate's stream is live,
with speculative entries for what a route has just sent and its engine has not yet said it
stored. Pure: keys arrive as plain ints (omnia's block keys) or packed (8 big-endian bytes
each, as a lane sends them), media as ``kv.v1`` numbers.

Holds: ``KvBlockIndex`` (every run of one pool) and ``BlockSizes`` (the size a route's runs
agree on); ``ReplicaBlocks`` (one run as held) is ``core/kv_keys``'s. Since 1.1 (D43) the runs
themselves are kept by the selected ``KvKeys`` implementation (Rust where the
``omnia-infer-kv`` wheel imports, else omnia-infer's own ``PythonIndex``, the oracle):
``KvBlockIndex`` owns the clock and the bounds, and passes ``now`` to it.

Bounded: a run holds at most :attr:`KvBlockIndex.capacity` confirmed keys (oldest stored
first out, though an engine's removals normally keep it far smaller) and
:attr:`KvBlockIndex.speculative_capacity` speculative ones, each for
:attr:`KvBlockIndex.speculative_seconds`.
"""

from __future__ import annotations

import collections
import logging
import time
from typing import Callable, ClassVar, Collection, Mapping, Optional, Sequence, Union

from omnia_infer.core.kv_keys import KvKeys, KvKeysSelector, PackedKeys, ReplicaBlocks

_LOG = logging.getLogger(__name__)
#: ``kv.v1``'s media, by number: unspecified reads as the GPU.
UNSPECIFIED, GPU, CPU, DISK = 0, 1, 2, 3
#: Block keys: ints, or packed as 8 big-endian bytes each.
Keys = Union[Sequence[int], bytes]


class BlockSizes:
    """The block size every run of a route agrees on, said once in the log when two differ."""

    def __init__(self) -> None:
        self._warned = False

    def agreed(self, sizes: Collection[int]) -> Optional[int]:
        """The one size of ``sizes`` (0: unknown); None when one is unknown or two differ."""
        found = set(sizes)
        if len(found) == 1 and 0 not in found:
            return found.pop()
        if len(found - {0}) > 1 and not self._warned:
            self._warned = True
            _LOG.warning("replicas of one model report different KV block sizes %s; routing "
                         "stays approximate for them", sorted(found - {0}))
        return None


class KvBlockIndex:
    """One pool's runs (``<replica id>/<generation>``). Synchronous and lock-free: it changes
    only on the event loop, between a route's reads."""

    capacity: ClassVar[int] = 131_072
    speculative_capacity: ClassVar[int] = 16_384
    speculative_seconds: ClassVar[float] = 10.0
    #: What a block held in each medium saves, against one held on the GPU.
    TIER_WEIGHTS: ClassVar[Mapping[int, float]] = {GPU: 1.0, CPU: 0.5, DISK: 0.25}

    def __init__(self, clock: Callable[[], float] = time.monotonic, *,
                 capacity: Optional[int] = None, speculative_capacity: Optional[int] = None,
                 speculative_seconds: Optional[float] = None,
                 keys: Optional[KvKeys] = None) -> None:
        """The bounds default to the class's (a test lowers them here); ``keys``: the
        implementation (None: ``KvKeysSelector``'s)."""
        self._clock = clock
        self.keys = keys if keys is not None else KvKeysSelector.selected()
        self._index = self.keys.index(
            self.capacity if capacity is None else capacity,
            self.speculative_capacity if speculative_capacity is None else speculative_capacity,
            self.speculative_seconds if speculative_seconds is None else speculative_seconds)
        self._packed = self.keys.reads_packed
        self._sizes = BlockSizes()

    def __len__(self) -> int:
        """Confirmed entries over every run."""
        return len(self._index)

    def blocks(self, key: str) -> Optional[ReplicaBlocks]:
        """A copy of ``key``'s run as held now; None when unknown."""
        found = self._index.snapshot(key)
        if found is None:
            return None
        held, speculative, live, block_tokens = found
        return ReplicaBlocks(collections.OrderedDict(held), dict(speculative), live,
                             block_tokens)

    # --- what the engines say ------------------------------------------------------------------
    def reset(self, key: str, block_tokens: int) -> None:
        """``key``'s stream (re)starts: whatever was held of it is dropped, and it is live."""
        self._index.reset(key, block_tokens)

    def stored(self, key: str, blocks: Keys, medium: int, block_tokens: int = 0) -> None:
        """``key`` now holds ``blocks`` in ``medium`` (``block_tokens`` tokens each, when
        said); speculation on them is confirmed. Nothing for a run not live."""
        self._index.stored(key, self._arg(blocks), medium, block_tokens)

    def removed(self, key: str, blocks: Keys, medium: int) -> None:
        """``key`` no longer holds ``blocks`` in ``medium``; an unknown block is ignored."""
        self._index.removed(key, self._arg(blocks), medium)

    def cleared(self, key: str) -> None:
        """``key`` holds nothing now (its cache was reset, or it slept)."""
        self._index.cleared(key)

    # --- what the router predicts --------------------------------------------------------------
    def speculate(self, key: str, blocks: Keys) -> None:
        """A route sent ``blocks`` to ``key``: counted as held for
        :attr:`speculative_seconds`, until its engine says it stored them."""
        self._index.speculate(key, self._arg(blocks), self._clock())

    def live(self, keys: Collection[str]) -> bool:
        """Whether every run of ``keys`` streams (and there is one)."""
        return self._index.live(list(keys))

    def any_live(self) -> bool:
        return self._index.any_live()

    def stream(self, key: str) -> Optional[int]:
        """The tokens a block of ``key``'s run holds while its stream is live; None when it is
        not, or the size is not known yet (what the route table tells gateway workers)."""
        return self._index.stream(key)

    def block_tokens(self, keys: Collection[str]) -> Optional[int]:
        """The tokens a block holds on every run of ``keys``; None when one is unknown or two
        differ (said once in the log: the index is then not read)."""
        return self._sizes.agreed([self._index.size_of(key) for key in keys])

    def run(self, key: str, blocks: Keys) -> tuple[int, float]:
        """``(leading blocks, their value)``: how many of ``blocks``, from the first on and
        without a gap, ``key`` holds (confirmed, or speculative and unexpired), and what they
        save, each weighed by its fastest medium (1.0 on the GPU or speculative)."""
        return self._index.run(key, self._arg(blocks), self._clock())

    def retain(self, keys: Collection[str]) -> None:
        """Forget every run but ``keys`` (the pool's, running or starting)."""
        self._index.retain(list(keys))

    def _arg(self, blocks: Keys) -> Keys:
        """``blocks`` as the implementation reads them fastest: their bytes when they kept
        them and it reads bytes."""
        return blocks.packed if self._packed and type(blocks) is PackedKeys else blocks
