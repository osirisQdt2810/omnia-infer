"""What :class:`~omnia_infer.coordinator.placement.placement.Placement` reads and orders,
backed by a :class:`~omnia_infer.core.contracts.agent.NodeAgent`: the coordinator's side of the
seam (§6.3, "its inputs come from the agent inventory instead of local probes").

Holds: ``SliceView`` (a slice's devices and their eligibility, from one inventory read),
``ReplicaView`` (one running replica, from its report; unloaded through the agent),
``PoolDrain`` (a resident's pool door and the agent's drain mark, in a fixed order).

All of it is synchronous and awaits nothing but an unload: a view is read within one placement
step, never across an await.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Optional

from omnia_infer.core.devices import Eligibility

if TYPE_CHECKING:
    from omnia_infer.coordinator.placement.placement import Drainable
    from omnia_infer.core.contracts.agent.messages import ReplicaReport
    from omnia_infer.core.contracts.agent.node import NodeAgent
    from omnia_infer.core.devices import Device


class SliceView:
    """One slice of an agent's machine as placement's devices: each :meth:`effective_devices`
    is one inventory read, and :meth:`eligibility` answers from that same read."""

    #: Why a device the last read did not hold may not be taken: fail safe.
    NOT_IN_INVENTORY = "not in the agent's inventory"

    def __init__(self, agent: "NodeAgent", slice_name: str) -> None:
        self.agent = agent
        self.slice_name = slice_name
        self._eligibility: dict[str, Eligibility] = {}

    def effective_devices(self) -> list["Device"]:
        """The slice's devices now (``DeviceError`` as the agent's probe raises it)."""
        report = self.agent.inventory(self.slice_name)
        self._eligibility = {d.device.id: d.eligibility for d in report.devices}
        return [d.device for d in report.devices]

    def eligibility(self, device: "Device") -> Eligibility:
        return self._eligibility.get(device.id, Eligibility(False, self.NOT_IN_INVENTORY))


@dataclasses.dataclass(frozen=True)
class ReplicaView:
    """One running replica as placement's resident worker: what its report says, and an unload
    that the agent carries out. Equal by agent and id, whatever its report says now."""

    agent: "NodeAgent"
    replica_id: str
    report: "ReplicaReport" = dataclasses.field(compare=False)

    @property
    def device(self) -> Optional["Device"]:
        return self.report.device

    @property
    def running(self) -> bool:
        return self.report.running

    def idle_seconds(self) -> float:
        return self.report.idle_seconds

    async def unload(self, reason: str) -> None:
        await self.agent.unload(self.replica_id, reason)


@dataclasses.dataclass(frozen=True)
class PoolDrain:
    """A resident's pool as placement drains it: the pool's door, and the agent's mark on the
    replica. Draining closes the door before the agent marks the replica, and undraining clears
    the mark before the door opens; both happen on the loop at once, so no request slips in
    between."""

    pool: "Drainable"
    agent: "NodeAgent"
    replica_id: str

    def busy(self) -> int:
        return self.pool.busy()

    def drain(self) -> None:
        self.pool.drain()
        self.agent.drain(self.replica_id)

    def undrain(self) -> None:
        self.agent.undrain(self.replica_id)
        self.pool.undrain()
