"""What the router remembers of where it sent requests (§6.6, approximate prefix affinity; §6.2,
session affinity): a prediction of what each replica holds in its cache, never read from the
engine (D7). Keyed by one run of one replica (``<replica id>/<generation>``), so a replica that
restarts starts with nothing. Beside it, since 0.17, the precise index its engines' KV events
fill (:class:`~omnia_infer.inference.serving.routing.kv_index.KvBlockIndex`, D25).

Holds: ``PrefixIndex`` (the prompt chunk hashes sent to each replica run, LRU),
``SessionTable`` (the replica run each session went to last, for a while) and
``AffinityMemory`` (both, updated after every route, and the KV block index; scorers only read
it).
"""

from __future__ import annotations

import collections
import time
from typing import TYPE_CHECKING, Callable, ClassVar, Collection, Optional, Sequence

from omnia_infer.inference.serving.routing.kv_index import BlockIndex, KvBlockIndex

if TYPE_CHECKING:
    from omnia_infer.inference.serving.routing.request import RouteRequest


class PrefixIndex:
    """Per replica run, the chunk hashes sent to it, least recently used first."""

    #: Chunk hashes remembered per replica run (about 1 MB in all at this size).
    capacity: ClassVar[int] = 8192

    def __init__(self) -> None:
        self._held: dict[str, collections.OrderedDict[int, None]] = {}

    def run(self, key: str, chunks: Sequence[int]) -> int:
        """How many of ``chunks``, from the first on and without a gap, ``key`` holds: a chunk
        held without the ones before it saves nothing."""
        held = self._held.get(key)
        if not held:
            return 0
        count = 0
        for chunk in chunks:
            if chunk not in held:
                break
            count += 1
        return count

    def add(self, key: str, chunks: Sequence[int]) -> None:
        """Remember ``chunks`` as sent to ``key``, touching those it holds. The leading chunks
        are touched last, so they are the last to be forgotten (the way an engine's prefix
        cache evicts a prompt from its tail)."""
        held = self._held.setdefault(key, collections.OrderedDict())
        for chunk in reversed(chunks):
            if chunk in held:
                held.move_to_end(chunk)
            else:
                held[chunk] = None
        while len(held) > self.capacity:
            held.popitem(last=False)

    def retain(self, keys: Collection[str]) -> None:
        """Forget every replica run but ``keys``."""
        for key in [k for k in self._held if k not in keys]:
            del self._held[key]


class SessionTable:
    """Session digest -> the replica run it went to last, for :attr:`ttl_seconds` after."""

    ttl_seconds: ClassVar[float] = 600.0
    capacity: ClassVar[int] = 10_000

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        #: Session -> (key, expiry), oldest put first.
        self._owners: collections.OrderedDict[str, tuple[str, float]] = collections.OrderedDict()
        #: Every key a session may point at (a superset): :meth:`retain` scans only when one
        #: of them is gone.
        self._keys: frozenset[str] = frozenset()

    def __len__(self) -> int:
        return len(self._owners)

    def owner(self, session: str) -> Optional[str]:
        """The replica run ``session`` went to last; None if unknown or expired."""
        entry = self._owners.get(session)
        if entry is None or entry[1] <= self._clock():
            return None
        return entry[0]

    def put(self, session: str, key: str) -> None:
        """``session`` went to ``key`` now; expired and (past :attr:`capacity`) the oldest
        sessions are dropped."""
        now = self._clock()
        self._owners.pop(session, None)
        self._owners[session] = (key, now + self.ttl_seconds)
        if key not in self._keys:
            self._keys = self._keys | {key}
        while self._owners:
            _first, (_key, expiry) = next(iter(self._owners.items()))
            if expiry > now and len(self._owners) <= self.capacity:
                break
            self._owners.popitem(last=False)

    def retain(self, keys: Collection[str]) -> None:
        """Drop the sessions that point at a replica run not in ``keys``."""
        live = frozenset(keys)
        if self._keys <= live:
            self._keys = live
            return
        for session in [s for s, (key, _expiry) in self._owners.items() if key not in live]:
            del self._owners[session]
        self._keys = live


class AffinityMemory:
    """The router's memory of one pool: what it sent where. Updated after every route, whatever
    the profile, so the predicted prefix hits are counted under any picker. Its :attr:`kv` is
    filled by the engines' events (``KvFeed``) and kept to the pool's runs by the pool itself:
    a route's :meth:`retain` leaves it alone."""

    def __init__(self, prefixes: Optional[PrefixIndex] = None,
                 sessions: Optional[SessionTable] = None,
                 kv: Optional[BlockIndex] = None) -> None:
        self.prefixes = prefixes or PrefixIndex()
        self.sessions = sessions or SessionTable()
        self.kv: BlockIndex = kv if kv is not None else KvBlockIndex()

    def remember(self, request: "RouteRequest", key: str) -> None:
        """``request`` went to ``key``."""
        if request.chunks:
            self.prefixes.add(key, request.chunks)
        if request.session:
            self.sessions.put(request.session, key)

    def retain(self, keys: Collection[str]) -> None:
        """Forget every replica run but ``keys`` (the running ones)."""
        self.prefixes.retain(keys)
        self.sessions.retain(keys)
