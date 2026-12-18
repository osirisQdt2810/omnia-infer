"""``PythonIndex``: what each replica run's engine holds, omnia-infer's own implementation and
the oracle (D25); ``ReplicaBlocks``, one run as held.

Per run: each key held -> the media it is held in (a bitmask, ``1 << medium``), oldest stored
first and at most ``capacity``; each speculative key -> when it expires, at most
``speculative_capacity``, each for ``speculative_seconds``; whether its stream is live (a reset
has been read); the tokens a block holds. The time is given by the caller (``now``), never read.
"""

from __future__ import annotations

import collections
import dataclasses
import struct
from typing import Any, Optional, Sequence

#: ``kv.v1``'s GPU medium: what an unspecified medium (0) reads as.
_GPU = 1
#: A held block's media bitmask -> what it saves: its fastest medium's weight (0 for none known).
_WORTH = tuple(max((w for m, w in ((1, 1.0), (2, 0.5), (3, 0.25)) if mask & (1 << m)),
                   default=0.0) for mask in range(16))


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


def unpacked(blocks: Any) -> Sequence[int]:
    """``blocks`` as ints (packed keys, 8 big-endian bytes each, unpacked)."""
    if isinstance(blocks, (bytes, bytearray)):
        return struct.unpack(f">{len(blocks) // 8}Q", bytes(blocks[:len(blocks) // 8 * 8]))
    return blocks


class PythonIndex:
    """One pool's runs (``<replica id>/<generation>``)."""

    def __init__(self, capacity: int, speculative_capacity: int,
                 speculative_seconds: float) -> None:
        self.capacity = capacity
        self.speculative_capacity = speculative_capacity
        self.speculative_seconds = speculative_seconds
        self._runs: dict[str, ReplicaBlocks] = {}

    def __len__(self) -> int:
        """Confirmed entries over every run."""
        return sum(len(run.held) for run in self._runs.values())

    def reset(self, key: str, block_tokens: int) -> None:
        self._runs[key] = ReplicaBlocks(live=True, block_tokens=block_tokens)

    def stored(self, key: str, blocks: Any, medium: int, block_tokens: int = 0) -> None:
        run = self._live_run(key)
        if run is None:
            return
        if block_tokens and block_tokens != run.block_tokens:
            if run.block_tokens:  # a run never changes its size: start it again
                run = self._runs[key] = ReplicaBlocks(live=True)
            run.block_tokens = block_tokens
        bit = 1 << (medium or _GPU)
        for block in unpacked(blocks):
            run.held[block] = run.held.get(block, 0) | bit
            run.held.move_to_end(block)
            run.speculative.pop(block, None)
        while len(run.held) > self.capacity:
            run.held.popitem(last=False)

    def removed(self, key: str, blocks: Any, medium: int) -> None:
        run = self._live_run(key)
        if run is None:
            return
        bit = 1 << (medium or _GPU)
        for block in unpacked(blocks):
            media = run.held.get(block)
            if media is None:
                continue
            if media & ~bit:
                run.held[block] = media & ~bit
            else:
                del run.held[block]

    def cleared(self, key: str) -> None:
        run = self._live_run(key)
        if run is not None:
            run.held.clear()
            run.speculative.clear()

    def speculate(self, key: str, blocks: Any, now: float) -> None:
        run = self._live_run(key)
        if run is None:
            return
        expiry = now + self.speculative_seconds
        for block in unpacked(blocks):
            if block in run.held:
                continue
            run.speculative.pop(block, None)
            run.speculative[block] = expiry
        while len(run.speculative) > self.speculative_capacity:
            del run.speculative[next(iter(run.speculative))]

    def run(self, key: str, blocks: Any, now: float) -> tuple[int, float]:
        """``(leading blocks, their value)``: how many of ``blocks``, from the first on and
        without a gap, ``key`` holds (confirmed, or speculative and unexpired at ``now``), each
        weighed by its fastest medium (1.0 on the GPU or speculative)."""
        run = self._runs.get(key)
        if run is None or not run.live:
            return 0, 0.0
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

    def live(self, keys: list[str]) -> bool:
        return bool(keys) and all(self._live_run(key) is not None for key in keys)

    def any_live(self) -> bool:
        return any(run.live for run in self._runs.values())

    def stream(self, key: str) -> Optional[int]:
        run = self._live_run(key)
        return run.block_tokens if run is not None and run.block_tokens else None

    def size_of(self, key: str) -> int:
        """The block size ``key``'s run says, live or not; 0 when unknown."""
        run = self._runs.get(key)
        return run.block_tokens if run is not None else 0

    def retain(self, keys: list[str]) -> None:
        kept = set(keys)
        for key in [k for k in self._runs if k not in kept]:
            del self._runs[key]

    def snapshot(self, key: str) -> Optional[tuple[list, list, bool, int]]:
        run = self._runs.get(key)
        if run is None:
            return None
        return (list(run.held.items()), list(run.speculative.items()), run.live,
                run.block_tokens)

    def _live_run(self, key: str) -> Optional[ReplicaBlocks]:
        run = self._runs.get(key)
        return run if run is not None and run.live else None
