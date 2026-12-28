"""What the coordinator ordered this agent process to run.

    PlacedReplica  one ``place`` order: its run on this machine, as the agent reports it
    ReplicaBook    all of them, one per replica id
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Callable, Optional

if TYPE_CHECKING:
    from omnia_infer.core.contracts.agent.messages import LoadOrder
    from omnia_infer.core.contracts.agent.supervising import (
        ReplicaHost,
        ReplicaProcess,
        ReplicaRun,
    )
    from omnia_infer.core.contracts.engine.launch import WorkerLaunch
    from omnia_infer.core.devices import Device

_LOG = logging.getLogger(__name__)


class PlacedReplica:
    """One generation of a replica (a ``ReplicaProcess``): loaded once, as ordered. The next
    generation is another one."""

    def __init__(self, order: "LoadOrder", launch: "WorkerLaunch") -> None:
        self._order = order
        self.replica_id, self.model_id = order.replica_id, order.model
        self.generation, self.port = order.generation, order.port
        self.launch_spec = launch
        self.offload = 0.0
        #: Whether it is started and does not serve yet.
        self.loading = False
        self._run: Optional["ReplicaRun"] = None
        #: The run being stopped, or the last one that was.
        self._last: Optional["ReplicaRun"] = None
        self._started_at = 0.0

    @property
    def running(self) -> bool:
        return self._run is not None and self._run.poll() is None

    @property
    def device(self) -> Optional["Device"]:
        return self._order.device if self.running else None

    @property
    def pid(self) -> int:
        return self._run.pid if self._run is not None else 0

    def idle_seconds(self) -> float:
        """Since it started: its requests are not seen here."""
        return time.monotonic() - self._started_at if self._started_at else 0.0

    async def load(self, host: "ReplicaHost", device: "Device", *, offload: float = 0.0,
                   launched: Optional[Callable[[], None]] = None) -> None:
        _LOG.info("[%s] starting on %s", self.model_id, device.id)
        self.loading, self.offload = True, offload
        try:
            run = self._run = host.start(self._order, self.launch_spec)
            self._started_at = time.monotonic()
            await run.spawned()
            if launched is not None:
                launched()
            await run.ready()
        except BaseException:
            await self.unload("startup failed")
            raise
        finally:
            self.loading = False

    async def unload(self, reason: str) -> None:
        if self._run is not None:
            self._run, self._last = None, self._run
        if self._last is not None:
            await self._last.end(reason)


class ReplicaBook:
    """What ``place`` orders became: ``make(order, launch)`` builds the process for a new
    ``(replica id, generation)``; an order for a generation already held, or older, is a
    duplicate (``place`` is idempotent) within one epoch. A new epoch (:meth:`renew`) may be
    another coordinator's, counting generations from 1 again: an entry of an older epoch never
    makes an order a duplicate, and is replaced (its process stopped by whoever places)."""

    def __init__(self, make: Callable[["LoadOrder", "WorkerLaunch"], "ReplicaProcess"]) -> None:
        self._make = make
        self._entries: dict[str, tuple[int, "ReplicaProcess"]] = {}
        #: The replica ids placed in the current epoch.
        self._current: set[str] = set()

    def renew(self) -> None:
        """A new epoch begins: every entry held so far is of an older one."""
        self._current.clear()

    def adopt(self, order: "LoadOrder", launch: "WorkerLaunch") -> bool:
        """Take ``order`` on, replacing an older generation's (or an older epoch's) process;
        False for a duplicate (or stale) generation of this epoch, which changes nothing."""
        held = self._entries.get(order.replica_id)
        if held is not None and order.replica_id in self._current \
                and held[0] >= order.generation:
            return False
        self._entries[order.replica_id] = (order.generation, self._make(order, launch))
        self._current.add(order.replica_id)
        return True

    def process(self, replica_id: str) -> Optional["ReplicaProcess"]:
        held = self._entries.get(replica_id)
        return held[1] if held is not None else None

    def generation(self, replica_id: str) -> int:
        """The generation held for ``replica_id``; 0 for none."""
        held = self._entries.get(replica_id)
        return held[0] if held is not None else 0

    def forget(self, replica_id: str) -> None:
        self._entries.pop(replica_id, None)
        self._current.discard(replica_id)

    def processes(self) -> tuple["ReplicaProcess", ...]:
        return tuple(process for _generation, process in self._entries.values())
