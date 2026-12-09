"""Choosing a model's replica for each request (§6.2, D6): registered filters, then weighted
scorers, then a picker, configured by ``[routing]``. Built only for a pool that may run more
than one replica. Pure: it reads the gateway's own counts, and imports only the stdlib,
``core``, ``client`` and itself (L13).

    base.py        Candidate, RouteMeter (Protocol), Filter, Scorer, Picker, NEUTRAL; FILTERS,
                   SCORERS, PICKERS and their register_* decorators
    request.py     RouteRequest, SESSION_HEADER: the prompt's chained chunk hashes, the
                   session's digest
    affinity.py    PrefixIndex, SessionTable, AffinityMemory: what was sent where
    saturation.py  Saturated, SaturationDetector: every replica with too many waiting
    router.py      Router: one pool's pipeline, its memory and its detector
    filters/       free_slot, balanced
    scorers/       load, prefix, session
    pickers/       max_score, round_robin
"""

from omnia_infer.inference.serving.routing.affinity import (
    AffinityMemory,
    PrefixIndex,
    SessionTable,
)
from omnia_infer.inference.serving.routing.base import (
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
from omnia_infer.inference.serving.routing.request import SESSION_HEADER, RouteRequest
from omnia_infer.inference.serving.routing.router import Router
from omnia_infer.inference.serving.routing.saturation import Saturated, SaturationDetector

__all__ = ["FILTERS", "NEUTRAL", "PICKERS", "SCORERS", "SESSION_HEADER", "AffinityMemory",
           "Candidate", "Filter", "Picker", "PrefixIndex", "RouteMeter", "RouteRequest",
           "Router", "Saturated", "SaturationDetector", "Scorer", "SessionTable",
           "register_filter", "register_picker", "register_scorer"]
