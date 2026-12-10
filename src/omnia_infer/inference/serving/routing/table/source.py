"""Where a gateway reads the route table from (D20): a :class:`RouteTableSource`. In-process
it is the coordinator's own publisher, whose rows are built live (never stale); a test or an
out-of-process reader replays recorded snapshots (:class:`RecordedRouteTableSource`).

Holds: ``EnsureRefused`` (the coordinator could not start a replica), ``RouteTableSource`` (the
ABC) and ``RecordedRouteTableSource``.
"""

from __future__ import annotations

import abc
import asyncio
import contextlib
from typing import TYPE_CHECKING, Optional, Sequence

from omnia_infer.inference.serving.routing.table.routes import ModelRoutes, RouteTableSnapshot

if TYPE_CHECKING:
    from omnia_infer.client.schemas.values import ModelRef


class EnsureRefused(RuntimeError):
    """The coordinator could not start a replica for the request (``engine_busy``)."""


class RouteTableSource(abc.ABC):
    """The one way a gateway reads routes: a row on the hot path, the whole table to publish."""

    @abc.abstractmethod
    def routes(self, ref: "ModelRef") -> Optional[ModelRoutes]:
        """``ref``'s row; None when the table has none. Synchronous: the hot path never
        awaits it."""

    @abc.abstractmethod
    def current(self) -> RouteTableSnapshot:
        """The whole table now."""

    @abc.abstractmethod
    async def watch(self, known_epoch: int, known_version: int,
                    wait_seconds: float) -> RouteTableSnapshot:
        """The table, once it is newer than ``(known_epoch, known_version)``, or after
        ``wait_seconds`` with the same one."""


class RecordedRouteTableSource(RouteTableSource):
    """Recorded snapshots, replayed in order: :meth:`advance` moves to the next one."""

    def __init__(self, snapshots: Sequence[RouteTableSnapshot]) -> None:
        """Raises ValueError: no snapshot."""
        if not snapshots:
            raise ValueError("a recorded route table needs at least one snapshot")
        self._snapshots = list(snapshots)
        self._index = 0
        self._changed = asyncio.Event()

    def routes(self, ref: "ModelRef") -> Optional[ModelRoutes]:
        return self.current().routes(ref.id, ref.mode.value)

    def current(self) -> RouteTableSnapshot:
        return self._snapshots[self._index]

    def advance(self) -> RouteTableSnapshot:
        """The next snapshot (the last one stays); a watcher wakes."""
        self._index = min(self._index + 1, len(self._snapshots) - 1)
        self._changed.set()
        self._changed = asyncio.Event()
        return self.current()

    async def watch(self, known_epoch: int, known_version: int,
                    wait_seconds: float) -> RouteTableSnapshot:
        snapshot = self.current()
        if (snapshot.epoch, snapshot.version) != (known_epoch, known_version):
            return snapshot
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self._changed.wait(), max(0.0, wait_seconds))
        return self.current()
