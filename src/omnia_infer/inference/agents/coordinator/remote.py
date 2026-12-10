"""``RemoteAgent``: every agent process of this host, and of every node that joined, as the
coordinator's one ``NodeAgent`` (§5.5, phases 2 and 3). Its devices are the union of the live
agents' last snapshots, this host's first, then each node's by name; a replica runs on the agent
that holds its seat's device. A node's device takes a model only if that node holds its engine
for the mode and its weights (:meth:`RemoteAgent.accepts`); this host's take anything (one home).
``ModelManager``, ``Placement`` and their views are the same as over ``LocalAgent``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Iterable, Mapping, Optional, Sequence

from omnia_infer.inference.agents.messages import LoadSnapshot, ReplicaLoad, SliceReport
from omnia_infer.inference.agents.node import AgentLost
from omnia_infer.inference.agents.supervisor import ReplicaProcess, SupervisingAgent
from omnia_infer.inference.engines.gauges import EngineLoad

if TYPE_CHECKING:
    from omnia_infer.devices import Device
    from omnia_infer.inference.agents.coordinator.directory import AgentDirectory
    from omnia_infer.inference.agents.coordinator.session import AgentSession
    from omnia_infer.inference.agents.messages import LoadOrder


class RemoteAgent(SupervisingAgent):
    """The coordinator's handles (``workers()``) on replicas that agent processes run."""

    def __init__(self, directory: "AgentDirectory", *, slices: Sequence[str],
                 workers: Callable[[], Iterable[ReplicaProcess]],
                 agent_id: str = "remote",
                 local_only: Callable[[str], bool] = lambda _engine: False) -> None:
        """``slices``: the slices this host's agents are declared to cover, so a placement is
        built for each even while its agents restart. ``local_only(engine)``: an engine this
        host runs from a binary of its own (an operator's), whose path no node has."""
        super().__init__(workers, agent_id)
        self.directory = directory
        self._slices = tuple(slices)
        self._local_only = local_only

    def slices(self) -> tuple[str, ...]:
        return self._slices

    def inventory(self, slice_name: str) -> SliceReport:
        """The live agents' devices of ``slice_name``, as last reported: this host's first, then
        each node's, each in index order. A lost agent's devices are not among them (never
        double-booked)."""
        if slice_name not in self._slices:
            raise KeyError(slice_name)
        devices = [d for s in self.directory.sessions() for d in s.devices(slice_name)]
        return SliceReport(slice_name, tuple(sorted(
            devices, key=lambda d: (d.device.node, d.device.index))))

    # --- what a node holds ---------------------------------------------------------------------
    def accepts(self, engine: str, model: str,
                mode: str) -> Optional[Callable[["Device"], bool]]:
        """A device of this host always; a node's only while it is live and holds ``engine``
        for ``mode`` and ``model``'s weights (never for an engine :attr:`local_only`)."""
        local_only = self._local_only(engine)

        def accepted(device: "Device") -> bool:
            if not device.node:
                return True
            if local_only:
                return False
            session = self.directory.session(device.node)
            if session is None or session.lost:
                return False
            held = session.installed()
            return held.holds_engine(engine, mode) and held.holds_model(model)

        return accepted

    def holds_engine(self, engine: str, mode: str) -> bool:
        """Whether a live node holds ``engine`` prepared for ``mode``."""
        return any(s.installed().holds_engine(engine, mode) for s in self._live_nodes())

    def holds_model(self, model: str) -> bool:
        """Whether a live node holds ``model``'s weights."""
        return any(s.installed().holds_model(model) for s in self._live_nodes())

    def _live_nodes(self) -> Iterable["AgentSession"]:
        return (s for s in self.directory.sessions() if s.node)

    def last_loads(self) -> Mapping[str, EngineLoad]:
        """Each replica's engine load as its agent last reported it, by replica id."""
        return {load.replica_id: load.load for s in self.directory.sessions()
                for load in s.loads()}

    async def engine_load(self) -> LoadSnapshot:
        """Every running replica's engine load, as its agent last reported it; unknown where it
        has not."""
        cached = self.last_loads()
        return LoadSnapshot(self.agent_id, tuple(
            ReplicaLoad(r.replica_id, r.model, cached.get(r.replica_id, EngineLoad()))
            for r in self.replicas() if r.running))

    def _host_for(self, order: "LoadOrder") -> "AgentSession":
        session = self.directory.host_of(order.device.id)
        if session is None:
            raise AgentLost(f"no live agent holds {order.device.id}")
        return session
