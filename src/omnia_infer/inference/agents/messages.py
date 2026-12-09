"""What the coordinator and a node agent tell each other (§5.2): frozen stdlib dataclasses of
plain values, so ``client.codec.Codec`` carries each one over HTTP+JSON unchanged (D10). None
holds a live object: a replica is named by its id, a device by its report.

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
    """Where a replica is in its life. ``failed`` and ``lost`` arrive with the agent's events
    (0.13)."""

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

    @property
    def running(self) -> bool:
        return self.state is not ReplicaState.STOPPED


@dataclasses.dataclass(frozen=True)
class LoadOrder:
    """Start replica ``replica_id`` on ``device``, ``offload`` of its weights in system RAM
    (§5.2's ``place``; the launch spec and a generation join it in 0.13)."""

    replica_id: str
    device: Device
    offload: float = 0.0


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
