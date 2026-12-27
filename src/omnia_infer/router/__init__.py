"""Choosing a model's replica for each request (§6.2, D6): registered filters, then weighted
scorers, then a picker, configured by ``[routing]`` and carried in the route table (D20). A
profile is set only for a pool that may run more than one replica. Pure: it reads the gateway's
own counts, and imports only the stdlib, ``core``, ``client`` and itself (L13).

    base.py        Candidate, RouteMeter (Protocol), Filter, Scorer, Picker, NEUTRAL; FILTERS,
                   SCORERS, PICKERS and their register_* decorators
    request.py     RouteRequest, SESSION_HEADER: the prompt's chained chunk hashes, the session's
                   digest
    affinity.py    PrefixIndex, SessionTable, AffinityMemory: what was sent where
    kv_index.py    ReplicaBlocks, KvBlockIndex: what each run's engine says it holds (D25)
    saturation.py  Saturated, SaturationDetector: every replica with too many waiting
    router.py      Router: one pool's pipeline, its memory and its detector
    chooser.py     ReplicaCount, RouteChooser: one model's choice over its route-table row
    filters/       First step: rule out copies that should not get the request.
    scorers/       Second step: give each remaining copy marks.
    pickers/       Last step: choose one copy from the marks.
    prompts/       Cuts a prompt exactly as the model will, to recognise cached beginnings.
"""

from omnia_infer.core.contracts.routing.routes import ROUTING_WIRE, ModelRoutes, RouteTableSnapshot
from omnia_infer.core.contracts.routing.source import (
    EnsureRefused,
    RecordedRouteTableSource,
    RouteTableSource,
)
from omnia_infer.router.base import (
    FILTERS,
    NEUTRAL,
    PICKERS,
    SCORERS,
    Candidate,
    Filter,
    Picker,
    RouteMeter,
    Scorer,
    register_filter,
    register_picker,
    register_scorer,
)
from omnia_infer.router.chooser import ReplicaCount, RouteChooser
from omnia_infer.router.memory.affinity import (
    AffinityMemory,
    PrefixIndex,
    SessionTable,
)
from omnia_infer.router.memory.kv_index import KvBlockIndex, ReplicaBlocks
from omnia_infer.router.request import SESSION_HEADER, RouteRequest
from omnia_infer.router.router import Router
from omnia_infer.router.saturation import Saturated, SaturationDetector

__all__ = ["FILTERS", "NEUTRAL", "PICKERS", "ROUTING_WIRE", "SCORERS", "SESSION_HEADER",
           "AffinityMemory", "Candidate", "EnsureRefused", "Filter", "KvBlockIndex", "ModelRoutes",
           "Picker", "PrefixIndex", "RecordedRouteTableSource", "ReplicaBlocks", "ReplicaCount",
           "RouteChooser", "RouteMeter", "RouteRequest", "RouteTableSnapshot", "RouteTableSource",
           "Router", "Saturated", "SaturationDetector", "Scorer", "SessionTable",
           "register_filter", "register_picker", "register_scorer"]
