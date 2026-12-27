"""``ReplicaBook``: the replicas an agent process runs, one process per replica id, each with the
generation it was ordered as."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Optional

if TYPE_CHECKING:
    from omnia_infer.core.contracts.agent.messages import LoadOrder
    from omnia_infer.core.contracts.agent.supervising import ReplicaProcess
    from omnia_infer.core.contracts.engine.launch import WorkerLaunch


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
