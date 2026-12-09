"""What the coordinator and a node agent tell each other (§5.2): frozen stdlib dataclasses of
plain values, so ``client.codec.Codec`` carries each one over HTTP+JSON unchanged (D10). None
holds a live object: a replica is named by its id, a device by its report. On the agent
protocol's wire (``protocol.py``) each is a message of ``contracts/omnia/agent/v1/agent.proto``.

Holds: ``DeviceReport``, ``SliceReport`` (an agent's inventory), ``ReplicaState``,
``ReplicaReport`` (one replica it supervises), ``LoadOrder`` (start one), ``ReplicaLoad``,
``LoadSnapshot`` (its engines' own load figures).
"""

from __future__ import annotations

import dataclasses
import enum
from typing import Optional

from omnia_infer.devices.probe import Device, Eligibility
from omnia_infer.inference.engines.gauges import EngineLoad


@dataclasses.dataclass(frozen=True)
class DeviceReport:
    """One device as its agent reads it: memory, utilisation and who computes there (the
    :class:`Device`), and whether a new model may start there under the agent's ``[devices]
    exclusive``."""

    device: Device
    eligibility: Eligibility


@dataclasses.dataclass(frozen=True)
class SliceReport:
    """The devices of one slice of an agent's machine (today one per probe: ``cpu``,
    ``nvidia``, ...), in index order."""

    name: str
    devices: tuple[DeviceReport, ...] = ()


class ReplicaState(str, enum.Enum):
    """Where a replica is in its life. A failure or a loss is an agent event (``protocol.py``),
    not a state: what failed or was lost is stopped."""

    STARTING = "starting"
    READY = "ready"
    DRAINING = "draining"
    STOPPED = "stopped"


@dataclasses.dataclass(frozen=True)
class ReplicaReport:
    """One replica an agent supervises, as it stands now."""

    replica_id: str
    model: str
    state: ReplicaState
    #: Where it runs; None while it is stopped.
    device: Optional[Device] = None
    #: The share of its weights in system RAM rather than on its device.
    offload: float = 0.0
    #: Its loopback port, on the agent's own host.
    port: int = 0
    #: Seconds since its last request: relative, so no clock is shared between hosts.
    idle_seconds: float = 0.0
    #: Which run of it this is: the ``generation`` of the order that started it.
    generation: int = 0
    #: Its process tree's leader (on POSIX its group's id); 0 while none runs.
    pid: int = 0

    @property
    def running(self) -> bool:
        return self.state is not ReplicaState.STOPPED


@dataclasses.dataclass(frozen=True)
class LoadOrder:
    """Start replica ``replica_id`` on ``device``, ``offload`` of its weights in system RAM
    (§5.2's ``place``). An agent process also needs to know which model it is, which run
    (``generation``, so a stale order never touches a newer run) and the loopback ``port`` its
    engine is to serve on; an in-process agent reads those from its own replica."""

    replica_id: str
    device: Device
    offload: float = 0.0
    model: str = ""
    generation: int = 0
    port: int = 0


@dataclasses.dataclass(frozen=True)
class ReplicaLoad:
    """One replica's load as its engine reports it (D12)."""

    replica_id: str
    model: str
    load: EngineLoad = EngineLoad()


@dataclasses.dataclass(frozen=True)
class LoadSnapshot:
    """Every running replica's engine load on one agent, at one moment."""

    agent_id: str
    replicas: tuple[ReplicaLoad, ...] = ()


__all__ = ["DeviceReport", "LoadOrder", "LoadSnapshot", "ReplicaLoad", "ReplicaReport",
           "ReplicaState", "SliceReport"]
