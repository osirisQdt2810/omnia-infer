"""The route table's messages (``omnia.routing.v1``, D20): what the coordinator publishes about
every model's replicas and what a gateway reads to choose one, written as proto3 JSON by
:data:`ROUTING_WIRE` (``contracts/omnia/routing/v1/routing.proto``).

A row (:class:`ModelRoutes`) carries everything a choice needs: the replicas in the pool's own
order (ties go to the first), each one's state and engine gauges (D12: unknown stays absent),
the routing profile (:class:`RouteProfile`; absent when the pool runs one replica, so the body
is never read) and the admission limits. Zero values follow proto3: a profile's empty
``saturation`` reads as ``shadow`` and a ``saturation_waiting`` of 0 as 8.

Holds: ``RouteState``, ``WireMode``, ``SaturationMode``, ``ScorerWeight``, ``RouteProfile``,
``AdmissionLimits``, ``ReplicaGauges``, ``RouteReplica``, ``ModelRoutes``,
``RouteTableSnapshot``, ``WatchRequest``, ``RoutePaths``, ``ROUTING_WIRE``.
"""

from __future__ import annotations

import dataclasses
import enum
from typing import ClassVar, Optional

from omnia_infer.core.contracts.wire import ProtoJson, WireSchema
from omnia_infer.core.home.tables import RoutingSettings


class RouteState(enum.Enum):
    """A replica's state in the table: only a READY one is chosen (DRAINING, 1.0: its node is
    draining, and it finishes what it holds)."""

    UNSPECIFIED = 0
    STARTING = 1
    READY = 2
    DRAINING = 3


class WireMode(str, enum.Enum):
    """``ModelRoutes.mode`` on the wire; "" is a mode this reader does not know (unroutable)."""

    UNSPECIFIED = ""
    CPU = "cpu"
    GPU = "gpu"


class SaturationMode(str, enum.Enum):
    """``RouteProfile.saturation`` on the wire; "" (unspecified or unknown) reads as shadow."""

    UNSPECIFIED = ""
    OFF = "off"
    SHADOW = "shadow"
    ENFORCE = "enforce"


@dataclasses.dataclass(frozen=True)
class ScorerWeight:
    """One scorer of a profile and its weight, in the order written."""

    name: str = ""
    weight: float = 0.0


@dataclasses.dataclass(frozen=True)
class RouteProfile:
    """A pool's routing profile: :class:`~omnia_infer.core.home.tables.RoutingSettings` as it
    travels (the coordinator writes it resolved, so an empty ``filters`` means none)."""

    filters: tuple[str, ...] = ()
    scorers: tuple[ScorerWeight, ...] = ()
    picker: str = ""
    #: One of ``off``, ``shadow``, ``enforce``; "" reads as ``shadow``.
    saturation: str = ""
    #: 0 reads as :class:`RoutingSettings`'s default (8).
    saturation_waiting: int = 0
    #: ``kv_overlap``'s credit (0.19, D34); 0 reads as the default, 1.0.
    overlap_credit: float = 0.0

    @classmethod
    def of(cls, settings: RoutingSettings) -> RouteProfile:
        """``settings`` as written into the table (the default credit as 0, so a profile
        reads on the wire exactly as before 0.19)."""
        credit = settings.overlap_credit
        return cls(tuple(settings.filters),
                   tuple(ScorerWeight(name, float(weight)) for name, weight in settings.scorers),
                   settings.picker, settings.saturation, settings.saturation_waiting,
                   0.0 if credit == RoutingSettings.overlap_credit else credit)

    def settings(self) -> RoutingSettings:
        """The profile as settings; a zero value reads as the default."""
        default = RoutingSettings()
        return RoutingSettings(
            filters=tuple(self.filters),
            scorers=tuple((s.name, s.weight) for s in self.scorers),
            picker=self.picker or default.picker,
            saturation=self.saturation or SaturationMode.SHADOW.value,
            saturation_waiting=self.saturation_waiting or default.saturation_waiting,
            overlap_credit=(self.overlap_credit if 0 < self.overlap_credit <= 1
                            else default.overlap_credit))


@dataclasses.dataclass(frozen=True)
class AdmissionLimits:
    """How a pool admits requests: the engine's sequence limit, the waiting room, the waits,
    and whether the rooms order requests fairly across tenants (D23)."""

    sequence_limit: int = 0
    queue_depth: int = 0
    queue_timeout_seconds: float = 0.0
    load_wait_seconds: float = 0.0
    fair_queuing: bool = False


@dataclasses.dataclass(frozen=True)
class ReplicaGauges:
    """A replica's load as its engine last reported it (D12); None is unknown, never 0."""

    requests_running: Optional[int] = None
    requests_waiting: Optional[int] = None
    #: Share of its KV cache in use, 0..1 (``kv_usage_fraction`` on the wire).
    kv_usage: Optional[float] = None


@dataclasses.dataclass(frozen=True)
class RouteReplica:
    """One run of one replica: ``key`` is ``<replica id>/<generation>``."""

    key: str = ""
    state: RouteState = RouteState.UNSPECIFIED
    node: str = ""
    device: str = ""
    device_kind: str = ""
    base_url: str = ""
    #: Reached through its node's data port, not on this machine's loopback.
    proxied: bool = False
    gauges: Optional[ReplicaGauges] = None
    #: The tokens a KV block holds while its engine's KV event stream is live (D25); 0: none.
    kv_block_tokens: int = 0
    #: Where its engine tokenises a prompt for the router (D26); "": it does not.
    tokenize_path: str = ""


@dataclasses.dataclass(frozen=True)
class ModelRoutes:
    """One model in one mode: its replicas, in order, and how to choose among them."""

    model: str = ""
    #: ``cpu`` or ``gpu``; "" for a mode this reader does not know.
    mode: str = ""
    kind: str = ""
    engine: str = ""
    max_replicas: int = 0
    #: None: no router; the least loaded, ties to the first, and the body is never read.
    profile: Optional[RouteProfile] = None
    limits: AdmissionLimits = AdmissionLimits()
    #: The pool holds every new request at its door.
    draining: bool = False
    replicas: tuple[RouteReplica, ...] = ()


@dataclasses.dataclass(frozen=True)
class RouteTableSnapshot:
    """The whole table at one version of one epoch: rows sorted by ``(model, mode)``."""

    epoch: int = 0
    version: int = 0
    models: tuple[ModelRoutes, ...] = ()

    def routes(self, model: str, mode: str) -> Optional[ModelRoutes]:
        """``model``'s row in ``mode``; None when the table has none."""
        return next((r for r in self.models if r.model == model and r.mode == mode), None)


@dataclasses.dataclass(frozen=True)
class WatchRequest:
    """A reader's long-poll: the table it holds, and how long it may wait for a newer one."""

    known_epoch: int = 0
    known_version: int = 0
    wait_seconds: float = 0.0
    reader_id: str = ""


class RoutePaths:
    """Where the route table is served: ``/<package>.<service>/<method>``."""

    SERVICE: ClassVar[str] = "omnia.routing.v1.RouteTable"
    WATCH: ClassVar[str] = f"/{SERVICE}/Watch"


#: How ``routing.v1``'s values are written.
ROUTING_WIRE = ProtoJson(WireSchema(
    messages={
        "WatchRequest": WatchRequest, "RouteTableSnapshot": RouteTableSnapshot,
        "ScorerWeight": ScorerWeight, "RouteProfile": RouteProfile,
        "AdmissionLimits": AdmissionLimits, "ReplicaGauges": ReplicaGauges,
        "RouteReplica": RouteReplica, "ModelRoutes": ModelRoutes,
    },
    names={(ReplicaGauges, "kv_usage"): "kv_usage_fraction"},
    enums={RouteState: "ROUTE_STATE_", WireMode: "MODE_", SaturationMode: "SATURATION_MODE_"},
    string_enums={(ModelRoutes, "mode"): WireMode, (RouteProfile, "saturation"): SaturationMode},
))
