"""``FakeAgent``: a :class:`~omnia_infer.core.contracts.agent.NodeAgent` in memory. Its slices and
replicas are what a test gives it; every command is recorded, in order, in :attr:`commands`;
a load starts the replica at once (``launched()`` first)."""

from __future__ import annotations

import dataclasses
from typing import Callable, Iterable, Mapping, Optional, Sequence

from omnia_infer.core.contracts.agent.messages import (
    DeviceReport,
    LoadOrder,
    LoadSnapshot,
    ReplicaLoad,
    ReplicaReport,
    ReplicaState,
    SliceReport,
)
from omnia_infer.core.contracts.agent.node import NodeAgent, UnknownReplica
from omnia_infer.core.contracts.engine.gauges import EngineLoad
from omnia_infer.core.devices import Device


class FakeAgent(NodeAgent):
    def __init__(self, slices: Optional[Mapping[str, Sequence[Device]]] = None,
                 replicas: Iterable[ReplicaReport] = (), *, user_exclusive: bool = True,
                 agent_id: str = "fake") -> None:
        self.devices = {name: list(devices) for name, devices in (slices or {}).items()}
        self.reports = {r.replica_id: r for r in replicas}
        self.user_exclusive = user_exclusive
        #: Each engine's load, by replica id; unknown for one not given.
        self.loads: dict[str, EngineLoad] = {}
        #: ``("load", order)``, ``("unload", id, reason)``, ``("drain", id)``,
        #: ``("undrain", id)``, in the order they came.
        self.commands: list[tuple] = []
        self.inventory_reads = 0
        self._agent_id = agent_id

    @property
    def agent_id(self) -> str:
        return self._agent_id

    def slices(self) -> tuple[str, ...]:
        return tuple(self.devices)

    def inventory(self, slice_name: str) -> SliceReport:
        devices = self.devices[slice_name]
        self.inventory_reads += 1
        return SliceReport(slice_name, tuple(DeviceReport(d, d.eligibility(self.user_exclusive))
                                             for d in devices))

    def replicas(self) -> tuple[ReplicaReport, ...]:
        return tuple(self.reports.values())

    async def engine_load(self) -> LoadSnapshot:
        return LoadSnapshot(self.agent_id, tuple(
            ReplicaLoad(r.replica_id, r.model, self.loads.get(r.replica_id, EngineLoad()))
            for r in self.reports.values() if r.running))

    async def load(self, order: LoadOrder, *,
                   launched: Optional[Callable[[], None]] = None) -> ReplicaReport:
        self.commands.append(("load", order))
        if order.replica_id not in self.reports:
            raise UnknownReplica(order.replica_id)
        if launched is not None:
            launched()
        return self._set(order.replica_id, ReplicaState.READY, device=order.device,
                         offload=order.offload)

    async def unload(self, replica_id: str, reason: str) -> None:
        self.commands.append(("unload", replica_id, reason))
        if replica_id in self.reports:
            self._set(replica_id, ReplicaState.STOPPED, device=None, offload=0.0)

    def drain(self, replica_id: str) -> None:
        self.commands.append(("drain", replica_id))
        report = self.reports.get(replica_id)
        if report is not None and report.running:
            self._set(replica_id, ReplicaState.DRAINING)

    def undrain(self, replica_id: str) -> None:
        self.commands.append(("undrain", replica_id))
        report = self.reports.get(replica_id)
        if report is not None and report.state is ReplicaState.DRAINING:
            self._set(replica_id, ReplicaState.READY)

    def _set(self, replica_id: str, state: ReplicaState, **changes) -> ReplicaReport:
        report = dataclasses.replace(self.reports[replica_id], state=state, **changes)
        self.reports[replica_id] = report
        return report
