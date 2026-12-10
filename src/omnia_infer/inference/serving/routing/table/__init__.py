"""The route table (``omnia.routing.v1``, D20): what the coordinator publishes and a gateway
chooses from. Pure (L13): the stdlib, ``core``, ``client`` and ``routing`` only.

    routes.py   RouteState, WireMode, SaturationMode, ScorerWeight, RouteProfile,
                AdmissionLimits, ReplicaGauges, RouteReplica, ModelRoutes, RouteTableSnapshot,
                WatchRequest, RoutePaths, ROUTING_WIRE: the messages and their wire
    source.py   EnsureRefused, RouteTableSource (the ABC), RecordedRouteTableSource
"""

from omnia_infer.inference.serving.routing.table.routes import (
    ROUTING_WIRE,
    AdmissionLimits,
    ModelRoutes,
    ReplicaGauges,
    RoutePaths,
    RouteProfile,
    RouteReplica,
    RouteState,
    RouteTableSnapshot,
    SaturationMode,
    ScorerWeight,
    WatchRequest,
    WireMode,
)
from omnia_infer.inference.serving.routing.table.source import (
    EnsureRefused,
    RecordedRouteTableSource,
    RouteTableSource,
)

__all__ = ["ROUTING_WIRE", "AdmissionLimits", "EnsureRefused", "ModelRoutes",
           "RecordedRouteTableSource", "ReplicaGauges", "RoutePaths", "RouteProfile",
           "RouteReplica", "RouteState", "RouteTableSnapshot", "RouteTableSource",
           "SaturationMode", "ScorerWeight", "WatchRequest", "WireMode"]
