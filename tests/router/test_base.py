"""The router's registries hold exactly the plugins shipped, each name taken once; a candidate
has room below its limit."""

from __future__ import annotations

import pytest

from omnia_infer.router import FILTERS, PICKERS, SCORERS
from omnia_infer.router.base import Candidate, Filter, register_filter


def test_every_name_a_config_file_may_already_hold_is_still_there():
    assert {"balanced", "free_slot"} <= set(FILTERS.names())
    assert {"kv_overlap", "kv_room", "load", "prefix", "session"} <= set(SCORERS.names())
    assert {"max_score", "round_robin"} <= set(PICKERS.names())


def test_a_name_is_taken_once():
    with pytest.raises(ValueError, match="already registered"):
        @register_filter("free_slot")
        class Another(Filter):
            def keep(self, request, candidates, memory):
                return list(candidates)


def test_a_candidate_has_room_below_its_limit():
    assert Candidate("a/1", load=3, waiting=0, limit=4).has_room
    assert not Candidate("a/1", load=4, waiting=0, limit=4).has_room


def test_the_serving_meter_is_a_route_meter():
    """``RefMeter`` satisfies ``RouteMeter``: a route records through it."""
    from omnia_infer.client.schemas.values import Mode, ModelRef
    from omnia_infer.coordinator.metrics import ServingMetrics
    from omnia_infer.core.home.tables import RoutingSettings
    from omnia_infer.core.telemetry import MetricRegistry
    from omnia_infer.router import RouteMeter, Router, RouteRequest

    registry = MetricRegistry()
    meter: RouteMeter = ServingMetrics(registry).for_ref(ModelRef("qwen", Mode.GPU))
    Router.from_settings(RoutingSettings()).route(
        RouteRequest(chunks=(1,)), [Candidate("a/1", 0, 0, 1)], meter)
    text = registry.render()
    assert 'reason="only"' in text and 'outcome="missed"' in text
