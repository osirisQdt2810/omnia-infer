"""``RemoteAgent``: every agent process of this host as the coordinator's one ``NodeAgent``
(§5.5, phase 2). Its devices are the union of the live agents' last snapshots; a replica runs on
the agent that holds its seat's device. ``ModelManager``, ``Placement`` and their views are the
same as over ``LocalAgent``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Iterable, Sequence

from omnia_infer.inference.agents.messages import LoadSnapshot, ReplicaLoad, SliceReport
from omnia_infer.inference.agents.node import AgentLost
from omnia_infer.inference.agents.supervisor import ReplicaProcess, SupervisingAgent
from omnia_infer.inference.engines.gauges import EngineLoad

if TYPE_CHECKING:
    from omnia_infer.inference.agents.coordinator.directory import AgentDirectory
    from omnia_infer.inference.agents.coordinator.session import AgentSession
    from omnia_infer.inference.agents.messages import LoadOrder


class RemoteAgent(SupervisingAgent):
    """The coordinator's handles (``workers()``) on replicas that agent processes run."""

    def __init__(self, directory: "AgentDirectory", *, slices: Sequence[str],
                 workers: Callable[[], Iterable[ReplicaProcess]],
                 agent_id: str = "remote") -> None:
        """``slices``: the slices this host's agents are declared to cover, so a placement is
        built for each even while its agents restart."""
        super().__init__(workers, agent_id)
        self.directory = directory
        self._slices = tuple(slices)

    def slices(self) -> tuple[str, ...]:
        return self._slices

    def inventory(self, slice_name: str) -> SliceReport:
        """The live agents' devices of ``slice_name``, as last reported, in index order: a lost
        agent's devices are not among them (never double-booked)."""
        if slice_name not in self._slices:
            raise KeyError(slice_name)
        devices = [d for s in self.directory.sessions() for d in s.devices(slice_name)]
        return SliceReport(slice_name, tuple(sorted(devices, key=lambda d: d.device.index)))

    async def engine_load(self) -> LoadSnapshot:
        """Every running replica's engine load, as its agent last reported it; unknown where it
        has not."""
        cached = {load.replica_id: load.load for s in self.directory.sessions()
                  for load in s.loads()}
        return LoadSnapshot(self.agent_id, tuple(
            ReplicaLoad(r.replica_id, r.model, cached.get(r.replica_id, EngineLoad()))
            for r in self.replicas() if r.running))

    def _host_for(self, order: "LoadOrder") -> "AgentSession":
        session = self.directory.host_of(order.device.id)
        if session is None:
            raise AgentLost(f"no live agent holds {order.device.id}")
        return session
