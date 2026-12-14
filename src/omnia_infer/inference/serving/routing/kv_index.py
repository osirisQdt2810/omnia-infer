"""What each replica run's engine holds in its prefix cache, read from its own KV events (§6.6,
D25): the precise index the ``prefix`` scorer reads when every candidate's stream is live,
with speculative entries for what a route has just sent and its engine has not yet said it
stored. Pure: keys arrive as plain ints (omnia's block keys) or packed (8 big-endian bytes
each, as a lane sends them), media as ``kv.v1`` numbers.

Holds: ``BlockIndex`` (the surface a pool's router reads and the feed writes), ``ReplicaBlocks``
(one run's blocks, its speculative ones, and whether its stream is live) and ``KvBlockIndex``
(every run of one pool), with ``BlockSizes`` (the size a route's runs agree on, shared by
both). Since 1.1 (D43) a pool may hold the Rust index instead
(``replicas/native_kv.py``); ``KvBlockIndex`` stays the oracle it is tested against.

Bounded: a run holds at most :attr:`KvBlockIndex.capacity` confirmed keys (oldest stored
first out, though an engine's removals normally keep it far smaller) and
:attr:`KvBlockIndex.speculative_capacity` speculative ones, each for
:attr:`KvBlockIndex.speculative_seconds`.
"""

from __future__ import annotations

import collections
import dataclasses
import logging
import struct
import time
from typing import Callable, ClassVar, Collection, Mapping, Optional, Protocol, Sequence, Union

_LOG = logging.getLogger(__name__)
#: ``kv.v1``'s media, by number: unspecified reads as the GPU.
UNSPECIFIED, GPU, CPU, DISK = 0, 1, 2, 3
#: Block keys: ints, or packed as 8 big-endian bytes each.
Keys = Union[Sequence[int], bytes]


@dataclasses.dataclass
class ReplicaBlocks:
    """One run: each key it holds -> the media it holds it in (a bitmask, ``1 << medium``),
    oldest stored first; each speculative key -> when it expires; whether its stream is live
    (a reset has been read); the tokens a block holds."""

    held: collections.OrderedDict[int, int] = dataclasses.field(
        default_factory=collections.OrderedDict)
    speculative: dict[int, float] = dataclasses.field(default_factory=dict)
    live: bool = False
    block_tokens: int = 0


class BlockIndex(Protocol):
    """What a pool's router reads and its KV feed writes: ``KvBlockIndex``'s surface."""

    def __len__(self) -> int: ...

    def blocks(self, key: str) -> Optional[ReplicaBlocks]: ...

    def reset(self, key: str, block_tokens: int) -> None: ...

    def stored(self, key: str, blocks: Keys, medium: int, block_tokens: int = 0) -> None: ...

    def removed(self, key: str, blocks: Keys, medium: int) -> None: ...

    def cleared(self, key: str) -> None: ...

    def speculate(self, key: str, blocks: Keys) -> None: ...

    def live(self, keys: Collection[str]) -> bool: ...

    def any_live(self) -> bool: ...

    def stream(self, key: str) -> Optional[int]: ...

    def block_tokens(self, keys: Collection[str]) -> Optional[int]: ...

    def run(self, key: str, blocks: Keys) -> tuple[int, float]: ...

    def retain(self, keys: Collection[str]) -> None: ...


def unpacked(blocks: Keys) -> Sequence[int]:
    """``blocks`` as ints (packed keys unpacked)."""
    if isinstance(blocks, (bytes, bytearray)):
        return struct.unpack(f">{len(blocks) // 8}Q", bytes(blocks[:len(blocks) // 8 * 8]))
    return blocks


class BlockSizes:
    """The block size every run of a route agrees on (``block_tokens``), said once in the log
    when two differ: shared by both implementations."""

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


#: A held block's media bitmask -> what it saves: its fastest medium's weight (0 for none known).
_WORTH = tuple(max((w for m, w in ((GPU, 1.0), (CPU, 0.5), (DISK, 0.25)) if mask & (1 << m)),
                   default=0.0) for mask in range(16))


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
                 speculative_seconds: Optional[float] = None) -> None:
        """The bounds default to the class's; a test lowers them here."""
        self._clock = clock
        self._runs: dict[str, ReplicaBlocks] = {}
        self._sizes = BlockSizes()
        if capacity is not None:
            self.capacity = capacity  # type: ignore[misc]
        if speculative_capacity is not None:
            self.speculative_capacity = speculative_capacity  # type: ignore[misc]
        if speculative_seconds is not None:
            self.speculative_seconds = speculative_seconds  # type: ignore[misc]

    def __len__(self) -> int:
        """Confirmed entries over every run."""
        return sum(len(run.held) for run in self._runs.values())

    def blocks(self, key: str) -> Optional[ReplicaBlocks]:
        """``key``'s run as held now (read only); None when unknown."""
        return self._runs.get(key)

    # --- what the engines say ------------------------------------------------------------------
    def reset(self, key: str, block_tokens: int) -> None:
        """``key``'s stream (re)starts: whatever was held of it is dropped, and it is live."""
        self._runs[key] = ReplicaBlocks(live=True, block_tokens=block_tokens)

    def stored(self, key: str, blocks: Keys, medium: int, block_tokens: int = 0) -> None:
        """``key`` now holds ``blocks`` in ``medium`` (``block_tokens`` tokens each, when
        said); speculation on them is confirmed. Nothing for a run not live."""
        run = self._live_run(key)
        if run is None:
            return
        if block_tokens and block_tokens != run.block_tokens:
            if run.block_tokens:  # a run never changes its size: start it again
                run = self._runs[key] = ReplicaBlocks(live=True)
            run.block_tokens = block_tokens
        bit = 1 << (medium or GPU)
        for block in unpacked(blocks):
            run.held[block] = run.held.get(block, 0) | bit
            run.held.move_to_end(block)
            run.speculative.pop(block, None)
        while len(run.held) > self.capacity:
            run.held.popitem(last=False)

    def removed(self, key: str, blocks: Keys, medium: int) -> None:
        """``key`` no longer holds ``blocks`` in ``medium``; an unknown block is ignored."""
        run = self._live_run(key)
        if run is None:
            return
        bit = 1 << (medium or GPU)
        for block in unpacked(blocks):
            media = run.held.get(block)
            if media is None:
                continue
            if media & ~bit:
                run.held[block] = media & ~bit
            else:
                del run.held[block]

    def cleared(self, key: str) -> None:
        """``key`` holds nothing now (its cache was reset, or it slept)."""
        run = self._live_run(key)
        if run is not None:
            run.held.clear()
            run.speculative.clear()

    # --- what the router predicts --------------------------------------------------------------
    def speculate(self, key: str, blocks: Keys) -> None:
        """A route sent ``blocks`` to ``key``: counted as held for
        :attr:`speculative_seconds`, until its engine says it stored them."""
        run = self._live_run(key)
        if run is None:
            return
        expiry = self._clock() + self.speculative_seconds
        for block in unpacked(blocks):
            if block in run.held:
                continue
            run.speculative.pop(block, None)
            run.speculative[block] = expiry
        while len(run.speculative) > self.speculative_capacity:
            del run.speculative[next(iter(run.speculative))]

    def live(self, keys: Collection[str]) -> bool:
        """Whether every run of ``keys`` streams (and there is one)."""
        return bool(keys) and all(self._live_run(key) is not None for key in keys)

    def any_live(self) -> bool:
        return any(run.live for run in self._runs.values())

    def stream(self, key: str) -> Optional[int]:
        """The tokens a block of ``key``'s run holds while its stream is live; None when it is
        not, or the size is not known yet (what the route table tells gateway workers)."""
        run = self._live_run(key)
        return run.block_tokens if run is not None and run.block_tokens else None

    def block_tokens(self, keys: Collection[str]) -> Optional[int]:
        """The tokens a block holds on every run of ``keys``; None when one is unknown or two
        differ (said once in the log: the index is then not read)."""
        return self._sizes.agreed([self._runs[key].block_tokens if key in self._runs else 0
                                   for key in keys])

    def run(self, key: str, blocks: Keys) -> tuple[int, float]:
        """``(leading blocks, their value)``: how many of ``blocks``, from the first on and
        without a gap, ``key`` holds (confirmed, or speculative and unexpired), and what they
        save, each weighed by its fastest medium (1.0 on the GPU or speculative)."""
        run = self._runs.get(key)
        if run is None or not run.live:
            return 0, 0.0
        now = self._clock()
        count, value = 0, 0.0
        held, speculative, worth = run.held.get, run.speculative.get, _WORTH
        for block in unpacked(blocks):
            media = held(block)
            if media:
                value += worth[media & 0b1110]
            elif speculative(block, 0.0) > now:
                value += 1.0
            else:
                break
            count += 1
        return count, value

    def retain(self, keys: Collection[str]) -> None:
        """Forget every run but ``keys`` (the pool's, running or starting)."""
        for key in [k for k in self._runs if k not in keys]:
            del self._runs[key]

    def _live_run(self, key: str) -> Optional[ReplicaBlocks]:
        run = self._runs.get(key)
        return run if run is not None and run.live else None
