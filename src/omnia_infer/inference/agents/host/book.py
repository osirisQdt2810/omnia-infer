"""``ReplicaBook``: the replicas an agent process runs, one process per replica id, each with the
generation it was ordered as."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Optional

if TYPE_CHECKING:
    from omnia_infer.inference.agents.messages import LoadOrder
    from omnia_infer.inference.agents.supervisor import ReplicaProcess
    from omnia_infer.inference.engines.launch import WorkerLaunch


class ReplicaBook:
    """What ``place`` orders became: ``make(order, launch)`` builds the process for a new
    ``(replica id, generation)``; an order for a generation already held, or older, is a
    duplicate (``place`` is idempotent)."""

    def __init__(self, make: Callable[["LoadOrder", "WorkerLaunch"], "ReplicaProcess"]) -> None:
        self._make = make
        self._entries: dict[str, tuple[int, "ReplicaProcess"]] = {}

    def adopt(self, order: "LoadOrder", launch: "WorkerLaunch") -> bool:
        """Take ``order`` on, replacing an older generation's process; False for a duplicate
        (or stale) generation, which changes nothing."""
        held = self._entries.get(order.replica_id)
        if held is not None and held[0] >= order.generation:
            return False
        self._entries[order.replica_id] = (order.generation, self._make(order, launch))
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

    def processes(self) -> tuple["ReplicaProcess", ...]:
        return tuple(process for _generation, process in self._entries.values())
