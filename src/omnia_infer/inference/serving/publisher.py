"""``RoutePublisher``: the coordinator's route table (D20), the one
:class:`~omnia_infer.inference.serving.routing.table.source.RouteTableSource` a gateway reads in
process, and what ``Watch`` serves to a reader in another process.

A row is built live from its pool at each read (:meth:`RoutePublisher.routes`), so in process
the table is never stale: a replica that died is gone from the next request's row. The whole
table (:meth:`RoutePublisher.current`) is a state of the world, sorted by ``(model, mode)``,
versioned within an epoch: the version grows only when the content changed, and every run of
the coordinator opens a random epoch, so a reader never mistakes a restarted table for an old
one. A watcher waits on the change signal the pools give (:meth:`RoutePublisher.notify`) and
looks again every :attr:`RoutePublisher.tick_seconds`, which catches what no signal reports (a
process death, an agent's gauges): an external reader is at most a tick, one agent heartbeat
and its round trip behind. Nothing is built while nobody watches, and the watchers share one
build per change signal or tick, the signals of a burst taken together (a supervisor's gateway
workers each hold a watch, 0.18).

Holds: ``RouteEntry`` (a registered pool, as the publisher reads it) and ``RoutePublisher``.
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import random
import time
from typing import TYPE_CHECKING, Callable, ClassVar, Mapping, Optional, Protocol

from omnia_infer.core.wire import UINT32_MAX
from omnia_infer.inference.serving.routing.table.routes import ModelRoutes, RouteTableSnapshot
from omnia_infer.inference.serving.routing.table.source import RouteTableSource

if TYPE_CHECKING:
    from omnia_infer.client.schemas.values import ModelRef
    from omnia_infer.inference.engines.gauges import EngineLoad
    from omnia_infer.inference.serving.replicas.pool import WorkerPool


class RouteEntry(Protocol):
    """One registered pool: ``ModelManager``'s entry satisfies it."""

    ref: "ModelRef"
    kind: str
    engine_name: str
    pool: "WorkerPool"


class RoutePublisher(RouteTableSource):
    """Synchronous reads on the event loop, so a snapshot is a consistent cut; no thread."""

    #: How often a watcher looks again with no change signal.
    tick_seconds: ClassVar[float] = 0.5
    #: The longest a watch waits for a change.
    max_wait_seconds: ClassVar[float] = 30.0
    #: How long a watcher woken by a change signal waits for the ones that follow before it
    #: looks: a burst of requests ending is one look, not one each.
    coalesce_seconds: ClassVar[float] = 0.05

    def __init__(self, entries: Mapping["ModelRef", RouteEntry], *,
                 loads: Callable[[], Mapping[str, "EngineLoad"]] = dict,
                 epoch: Optional[int] = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        """``entries``: the registered pools, read live. ``loads()``: each replica's engine
        gauges as last reported. ``epoch``: random (30 bits) unless given."""
        self._entries = entries
        self._loads = loads
        self.epoch = epoch if epoch is not None else self._new_epoch()
        self._clock = clock
        self._last = RouteTableSnapshot(self.epoch, 0)
        self._built = False
        self._changed = asyncio.Event()
        self._closed = False
        self._watchers = 0
        #: Change signals so far, and the table built for the watchers at the last
        #: ``(signal count, tick)``: one build shared by every watcher woken together.
        self._signals = 0
        self._shared: Optional[tuple[tuple[int, int], RouteTableSnapshot]] = None
        #: Told of each answered watch: whether the table it gave was newer (metrics).
        self.on_answer: Optional[Callable[[bool], None]] = None

    @staticmethod
    def _new_epoch() -> int:
        return random.SystemRandom().randrange(1, 1 << 30)

    # --- reading -------------------------------------------------------------------------------
    def routes(self, ref: "ModelRef") -> Optional[ModelRoutes]:
        """``ref``'s row, built from its pool now; None when it is not registered."""
        entry = self._entries.get(ref)
        if entry is None:
            return None
        return entry.pool.model_routes(ref, entry.kind, entry.engine_name, loads=self._loads())

    def current(self) -> RouteTableSnapshot:
        """The whole table now: the last snapshot when nothing changed, else the next
        version (a new epoch instead, should the version ever run out)."""
        loads = self._loads()
        models = tuple(sorted(
            (e.pool.model_routes(ref, e.kind, e.engine_name, loads=loads)
             for ref, e in list(self._entries.items())), key=lambda r: (r.model, r.mode)))
        if self._built and models == self._last.models:
            return self._last
        epoch, version = self._last.epoch, self._last.version + 1
        if version >= UINT32_MAX:
            epoch, version = self._new_epoch(), 1
            self.epoch = epoch
        self._last = RouteTableSnapshot(epoch, version, models)
        self._built = True
        return self._last

    @property
    def version(self) -> int:
        """The last version published (0 before the first)."""
        return self._last.version

    @property
    def watchers(self) -> int:
        """Watches waiting now."""
        return self._watchers

    # --- watching ------------------------------------------------------------------------------
    def notify(self) -> None:
        """Something may have changed: every watcher looks again. O(1)."""
        self._signals += 1
        self._changed.set()
        self._changed = asyncio.Event()

    def _for_watchers(self) -> RouteTableSnapshot:
        """:meth:`current`, built at most once per change signal and tick for every watcher."""
        stamp = (self._signals, math.floor(self._clock() / self.tick_seconds))
        if self._shared is None or self._shared[0] != stamp:
            self._shared = (stamp, self.current())
        return self._shared[1]

    def close(self) -> None:
        """Answer every watcher now, and every later watch at once (shutdown)."""
        self._closed = True
        self.notify()

    async def watch(self, known_epoch: int, known_version: int,
                    wait_seconds: float) -> RouteTableSnapshot:
        """The table, at once when the reader's is of another epoch or older; else once it
        changes, or after ``wait_seconds`` (0 to :attr:`max_wait_seconds`) with the same."""
        snapshot = self._for_watchers()
        if not self._closed and (snapshot.epoch, snapshot.version) == (known_epoch,
                                                                       known_version):
            snapshot = await self._wait(snapshot, max(0.0, min(wait_seconds,
                                                                self.max_wait_seconds)))
        if self.on_answer is not None:
            self.on_answer((snapshot.epoch, snapshot.version) != (known_epoch, known_version))
        return snapshot

    async def _wait(self, known: RouteTableSnapshot, wait_seconds: float) -> RouteTableSnapshot:
        deadline = self._clock() + wait_seconds
        self._watchers += 1
        try:
            while not self._closed:
                remaining = deadline - self._clock()
                if remaining <= 0:
                    break
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(self._changed.wait(),
                                           min(self.tick_seconds, remaining))
                    if not self._closed:
                        await asyncio.sleep(self.coalesce_seconds)
                snapshot = self._for_watchers()
                if snapshot is not known:
                    return snapshot
        finally:
            self._watchers -= 1
        return self._for_watchers()
