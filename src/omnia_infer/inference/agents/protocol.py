"""The agent protocol v1 (``omnia.agent.v1``, §5.2): what an agent process and the coordinator
send each other, where it is posted, and how each value is written on the wire.

The source of truth is ``contracts/omnia/agent/v1/agent.proto``. These dataclasses mirror it by
hand and a stdlib test checks them against its descriptor (D10, D16); :data:`AGENT_WIRE` writes
them as proto3 JSON. The transport is HTTP/1.1 on Connect-style unary paths (:class:`AgentPaths`):
the agent dials, the coordinator answers, and the version is in the path.

Holds: ``AgentPaths``, ``EventKind``, ``ReasonCode``, ``GaugeFormat``, ``Snapshot``,
``Registration``, ``Lease``, ``AgentEvent``, ``Report``, ``Beat``, ``PlaceCommand``,
``UnloadCommand``, ``Command``, ``CommandPoll``, ``CommandBatch``; ``SECRET_ENV``,
``AGENT_COMMAND_ENV`` and :data:`AGENT_WIRE`.
"""

from __future__ import annotations

import dataclasses
import enum
from typing import ClassVar, Optional

from omnia_infer.devices.probe import Device, Eligibility, EligibilityCode
from omnia_infer.inference.agents.messages import (
    DeviceReport,
    LoadOrder,
    ReplicaLoad,
    ReplicaReport,
    ReplicaState,
    SliceReport,
)
from omnia_infer.inference.agents.wire import ProtoJson, WireSchema
from omnia_infer.inference.engines.gauges import EngineGauges, EngineLoad
from omnia_infer.inference.engines.launch import WorkerLaunch

#: The run's secret, given to an agent process in its environment (never in its argv, which
#: ``ps`` shows); the agent reads it and removes it, so no engine inherits it.
SECRET_ENV = "OMNIA_INFER_AGENT_SECRET"
#: Test only: the argv prefix (a JSON list) ``serve`` starts an agent with, in place of this
#: Python's ``-m omnia_infer``, so another implementation can be swapped in (D16).
AGENT_COMMAND_ENV = "OMNIA_INFER_AGENT_COMMAND"


class AgentPaths:
    """Where each call is posted: ``/<package>.<service>/<method>``, so a v2 is a new path."""

    SERVICE: ClassVar[str] = "omnia.agent.v1.AgentControl"
    REGISTER: ClassVar[str] = f"/{SERVICE}/Register"
    REPORT: ClassVar[str] = f"/{SERVICE}/Report"
    POLL_COMMANDS: ClassVar[str] = f"/{SERVICE}/PollCommands"


class EventKind(str, enum.Enum):
    """What happened to one run of a replica, in the order it happened."""

    UNSPECIFIED = "unspecified"
    SPAWNED = "spawned"
    READY = "ready"
    FAILED = "failed"
    STOPPED = "stopped"


class ReasonCode(str, enum.Enum):
    """Why a run failed, as a code the coordinator maps to its own refusal."""

    UNSPECIFIED = "unspecified"
    INSUFFICIENT_MEMORY = "insufficient_memory"
    IN_USE_BY_ANOTHER_USER = "in_use_by_another_user"
    START_FAILED = "start_failed"
    UNKNOWN_REPLICA = "unknown_replica"
    INVALID_LAUNCH = "invalid_launch"


class GaugeFormat(str, enum.Enum):
    """``EngineGauges.format`` on the wire; each value is the format's own name."""

    UNSPECIFIED = ""
    PROMETHEUS = "prometheus"
    SLOTS = "slots"


@dataclasses.dataclass(frozen=True)
class Snapshot:
    """An agent's whole state: its slices (with eligibility), every replica it runs (with its
    generation and pid) and their engines' last loads. It replaces what the coordinator held."""

    slices: tuple[SliceReport, ...] = ()
    replicas: tuple[ReplicaReport, ...] = ()
    loads: tuple[ReplicaLoad, ...] = ()


@dataclasses.dataclass(frozen=True)
class Registration:
    """An agent says who it is and what it has: at start, and whenever told to again."""

    agent_id: str = ""
    agent_version: str = ""
    pid: int = 0
    snapshot: Snapshot = Snapshot()


@dataclasses.dataclass(frozen=True)
class Lease:
    """A registration's epoch and its timing, all set by the coordinator."""

    epoch: int = 0
    lease_seconds: float = 0.0
    heartbeat_seconds: float = 0.0
    poll_seconds: float = 0.0


@dataclasses.dataclass(frozen=True)
class AgentEvent:
    """One thing that happened to run ``generation`` of ``replica_id``."""

    kind: EventKind = EventKind.UNSPECIFIED
    replica_id: str = ""
    generation: int = 0
    #: ``SPAWNED``: its process tree's leader.
    pid: int = 0
    #: ``FAILED``: why, and in words.
    reason_code: ReasonCode = ReasonCode.UNSPECIFIED
    detail: str = ""


@dataclasses.dataclass(frozen=True)
class Report:
    """The one ordered stream: queued events in order, then a snapshot taken after them. It
    renews the lease."""

    agent_id: str = ""
    epoch: int = 0
    events: tuple[AgentEvent, ...] = ()
    snapshot: Optional[Snapshot] = None


@dataclasses.dataclass(frozen=True)
class Beat:
    """The coordinator's answer to a report: ``reregister`` when it no longer knows that epoch."""

    reregister: bool = False


@dataclasses.dataclass(frozen=True)
class PlaceCommand:
    """Start a run: idempotent on ``(order.replica_id, order.generation)``."""

    order: Optional[LoadOrder] = None
    launch: Optional[WorkerLaunch] = None


@dataclasses.dataclass(frozen=True)
class UnloadCommand:
    """Stop run ``generation`` of ``replica_id``."""

    replica_id: str = ""
    generation: int = 0
    reason: str = ""


@dataclasses.dataclass(frozen=True)
class Command:
    """One numbered command: exactly one of its members is set (a oneof); none is a kind this
    agent does not know, which it skips."""

    command_id: int = 0
    place: Optional[PlaceCommand] = None
    unload: Optional[UnloadCommand] = None

    @property
    def kind(self) -> str:
        """The member that is set: ``place``, ``unload``, or "" for an unknown one."""
        return "place" if self.place is not None else "unload" if self.unload is not None \
            else ""


@dataclasses.dataclass(frozen=True)
class CommandPoll:
    """An agent asks for commands, having done every one up to ``acked``."""

    agent_id: str = ""
    epoch: int = 0
    acked: int = 0


@dataclasses.dataclass(frozen=True)
class CommandBatch:
    """The commands not yet acknowledged, in order; ``reregister`` when the epoch is unknown."""

    commands: tuple[Command, ...] = ()
    reregister: bool = False


#: How v1's values are written: every message by its proto name, and where a dataclass differs.
AGENT_WIRE = ProtoJson(WireSchema(
    messages={
        "Device": Device, "Eligibility": Eligibility, "DeviceReport": DeviceReport,
        "SliceReport": SliceReport, "ReplicaReport": ReplicaReport, "EngineLoad": EngineLoad,
        "ReplicaLoad": ReplicaLoad, "Snapshot": Snapshot, "Registration": Registration,
        "Lease": Lease, "AgentEvent": AgentEvent, "Report": Report, "Beat": Beat,
        "EngineGauges": EngineGauges, "WorkerLaunch": WorkerLaunch, "LoadOrder": LoadOrder,
        "PlaceCommand": PlaceCommand, "UnloadCommand": UnloadCommand, "Command": Command,
        "CommandPoll": CommandPoll, "CommandBatch": CommandBatch,
    },
    names={(Eligibility, "reason"): "detail",
           (ReplicaReport, "offload"): "offload_fraction",
           (LoadOrder, "offload"): "offload_fraction",
           (EngineLoad, "kv_usage"): "kv_usage_fraction"},
    enums={EligibilityCode: "ELIGIBILITY_CODE_", ReplicaState: "REPLICA_STATE_",
           EventKind: "EVENT_KIND_", ReasonCode: "REASON_CODE_", GaugeFormat: "GAUGE_FORMAT_"},
    string_enums={(EngineGauges, "format"): GaugeFormat},
    # A state a newer agent knows and this coordinator does not still holds its device.
    unknown={ReplicaState: ReplicaState.STARTING},
    oneofs={Command: {"body": ("place", "unload")}},
    required={WorkerLaunch: ("health_path", "ready_timeout_seconds")},
))
