"""``RemoteAgent``: every agent process of this host, and of every node that joined, as the
coordinator's one ``NodeAgent`` (§5.5, phases 2 and 3). Its devices are the union of the live
agents' last snapshots, this host's first, then each node's by name; a replica runs on the agent
that holds its seat's device. A node's device takes a model only if that node holds its engine
for the mode and its weights (:meth:`RemoteAgent.accepts`); this host's take anything (one home).
No device of a draining agent (told to stop, 1.0) takes anything.
``ModelManager``, ``Placement`` and their views are the same as over ``LocalAgent``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Iterable, Mapping, Optional, Sequence

from omnia_infer.core.contracts.agent.messages import LoadSnapshot, ReplicaLoad, SliceReport
from omnia_infer.core.contracts.agent.node import AgentLost
from omnia_infer.core.contracts.agent.supervising import ReplicaProcess, SupervisingAgent
from omnia_infer.core.contracts.engine.gauges import EngineLoad

if TYPE_CHECKING:
    from omnia_infer.coordinator.agents.directory import AgentDirectory
    from omnia_infer.coordinator.agents.sessions.session import AgentSession
    from omnia_infer.core.contracts.agent.messages import LoadOrder
    from omnia_infer.core.devices import Device


class RemoteAgent(SupervisingAgent):
    """The coordinator's handles (``processes()``) on replicas that agent processes run."""

    def __init__(self, directory: "AgentDirectory", *, slices: Sequence[str],
                 processes: Callable[[], Iterable[ReplicaProcess]],
                 agent_id: str = "remote",
                 local_only: Callable[[str], bool] = lambda _engine: False,
                 local_holds: Callable[[str, str, str], bool] = lambda *_held: True,
                 node_slices: Sequence[str] = ()) -> None:
        """``slices``: the slices this host's agents are declared to cover, so a placement is
        built for each even while its agents restart. ``local_only(engine)``: an engine this
        host runs from a binary of its own (an operator's), whose path no node has.
        ``local_holds(engine, mode, model)``: whether this host itself can run ``model`` there
        (with nodes, a model may be installed on a node only). ``node_slices``: the only slices
        a node's devices are offered from (none named: any); a node's others still report its
        machine (its RAM)."""
        super().__init__(processes, agent_id)
        self.directory = directory
        self._slices = tuple(slices)
        self._local_only = local_only
        self._local_holds = local_holds
        self._node_slices = frozenset(node_slices)

    def slices(self) -> tuple[str, ...]:
        return self._slices

    def inventory(self, slice_name: str) -> SliceReport:
        """The live agents' devices of ``slice_name``, as last reported: this host's first, then
        each node's, each in index order. A lost agent's devices are not among them (never
        double-booked)."""
        if slice_name not in self._slices:
            raise KeyError(slice_name)
        devices = [d for s in self.directory.sessions() if self._offers(s, slice_name)
                   for d in s.devices(slice_name)]
        return SliceReport(slice_name, tuple(sorted(
            devices, key=lambda d: (d.device.node, d.device.index))))

    def _offers(self, session: "AgentSession", slice_name: str) -> bool:
        return not session.node or not self._node_slices or slice_name in self._node_slices

    def host_ram_free(self, device: "Device") -> Optional[int]:
        """System RAM free on ``device``'s machine, from the CPU its agent last reported, offered
        for placement or not (``[nodes] slices`` limits what runs there, not what is known)."""
        hosts = [d.device for s in self.directory.sessions() if s.node == device.node
                 for d in s.devices("cpu")]
        return hosts[0].free_mib if hosts and hosts[0].memory_known else None

    # --- what a node holds ---------------------------------------------------------------------
    def accepts(self, engine: str, model: str,
                mode: str) -> Optional[Callable[["Device"], bool]]:
        """A device of this host when this host can run ``model`` there; a node's only while it
        is live and holds ``engine`` for ``mode`` and ``model``'s weights, both (never for an
        engine :attr:`local_only`)."""
        local_only = self._local_only(engine)
        here = self._local_holds(engine, mode, model)

        def accepted(device: "Device") -> bool:
            if device.id in self.directory.draining():  # now: a placement may wait its turn
                return False
            if not device.node:
                return here
            if local_only:
                return False
            session = self.directory.session(device.node)
            return session is not None and not session.lost \
                and self._held(session, engine, mode, model)

        return accepted

    def draining(self) -> frozenset[str]:
        """The ids of the devices whose agent drains (told to stop): their replicas retire."""
        return self.directory.draining()

    def holds(self, engine: str, mode: str, model: str) -> bool:
        """Whether one live node holds both ``engine`` prepared for ``mode`` and ``model``'s
        weights (an engine this host runs from its own binary never counts)."""
        return not self._local_only(engine) and any(
            self._held(s, engine, mode, model) for s in self._live_nodes())

    @staticmethod
    def _held(session: "AgentSession", engine: str, mode: str, model: str) -> bool:
        installed = session.installed()
        return installed.holds_engine(engine, mode) and installed.holds_model(model)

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
