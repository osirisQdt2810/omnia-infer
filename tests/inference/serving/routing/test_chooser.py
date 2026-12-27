"""``RouteChooser``: with no profile the least loaded, ties to the first, nothing recorded; only
READY replicas the gateway counts, in table order; a draining row chooses none; the "room"
rule; an unknown plugin falls back to the default profile once, with a warning; a profile change
keeps the affinity memory; ``enforce`` refuses a saturated row."""

from __future__ import annotations

import logging

import pytest

from omnia_infer.core.home.tables import RoutingSettings
from omnia_infer.inference.serving.routing import (
    ReplicaCount,
    RouteChooser,
    RouteRequest,
    Saturated,
)
from omnia_infer.inference.serving.routing.table.routes import (
    AdmissionLimits,
    ModelRoutes,
    RouteProfile,
    RouteReplica,
    RouteState,
    ScorerWeight,
)
from tests.inference.serving.routing.test_router import SpyMeter

PROFILE = RouteProfile.of(RoutingSettings())
LIMITS = AdmissionLimits(sequence_limit=4, queue_depth=16)


def _row(*keys, profile=PROFILE, states=None, draining=False) -> ModelRoutes:
    states = states or [RouteState.READY] * len(keys)
    return ModelRoutes("m", "gpu", profile=profile, limits=LIMITS, draining=draining,
                       replicas=tuple(RouteReplica(k, s) for k, s in zip(keys, states,
                                                                         strict=True)))


def _counts(**loads) -> dict[str, ReplicaCount]:
    return {f"{k}/1": ReplicaCount(v, max(0, v - 4)) for k, v in loads.items()}


class TestNoProfile:
    def test_least_loaded_ties_to_the_first_and_nothing_recorded(self):
        meter = SpyMeter()
        chooser = RouteChooser(model="m")
        row = _row("a/1", "b/1", "c/1", profile=None)
        assert chooser.choose(row, _counts(a=3, b=1, c=1), RouteRequest(), meter) == "b/1"
        assert chooser.choose(row, _counts(a=0, b=0, c=0), RouteRequest(), meter) == "a/1"
        assert meter.calls == []
        assert not RouteChooser.reads_body(row)
        assert RouteChooser.reads_body(_row("a/1"))
        assert not RouteChooser.reads_body(None)


class TestCandidates:
    def test_only_ready_replicas_the_gateway_counts_in_table_order(self):
        chooser = RouteChooser(model="m")
        row = _row("a/1", "b/1", "c/1", profile=None,
                   states=[RouteState.STARTING, RouteState.READY, RouteState.READY])
        assert chooser.choose(row, _counts(a=0, c=0), RouteRequest(), SpyMeter()) == "c/1"
        assert chooser.choose(row, _counts(a=0), RouteRequest(), SpyMeter()) is None

    def test_a_draining_row_chooses_none(self):
        row = _row("a/1", draining=True)
        assert RouteChooser().choose(row, _counts(a=0), RouteRequest(), SpyMeter()) is None

    def test_one_with_room_is_chosen_over_full_rooms(self):
        meter = SpyMeter()
        counts = {"a/1": ReplicaCount(20, 16, queue_full=True), "b/1": ReplicaCount(30, 26)}
        assert RouteChooser(model="m").choose(_row("a/1", "b/1"), counts, RouteRequest(),
                                               meter) == "b/1"
        assert meter.reasons() == ["room"]


class TestProfiles:
    def test_an_unknown_plugin_falls_back_once_with_a_warning(self, caplog):
        chooser = RouteChooser(model="m")
        row = _row("a/1", "b/1", profile=RouteProfile(scorers=(ScorerWeight("future", 1.0),),
                                                      picker="max_score"))
        with caplog.at_level(logging.WARNING):
            for _ in range(3):
                assert chooser.choose(row, _counts(a=2, b=0), RouteRequest(),
                                      SpyMeter()) == "b/1"
        assert chooser.fallbacks == 1
        assert len([r for r in caplog.records if "default profile" in r.message]) == 1

    def test_zero_weights_fall_back_too(self):
        chooser = RouteChooser(model="m")
        row = _row("a/1", "b/1", profile=RouteProfile(scorers=(ScorerWeight("load", 0.0),)))
        assert chooser.choose(row, _counts(a=1, b=0), RouteRequest(), SpyMeter()) == "b/1"
        assert chooser.fallbacks == 1

    def test_a_profile_change_keeps_the_memory(self):
        chooser = RouteChooser(model="m")
        request = RouteRequest.of(b'{"prompt": "' + b"x" * 2048 + b'"}', {})
        first = chooser.choose(_row("a/1", "b/1"), _counts(a=0, b=0), request, SpyMeter())
        memory = chooser.router.memory
        other = RouteProfile.of(RoutingSettings(saturation_waiting=3))
        meter = SpyMeter()
        assert chooser.choose(_row("a/1", "b/1", profile=other), _counts(a=0, b=0), request,
                              meter) == first
        assert chooser.router.memory is memory
        assert meter.reasons() == ["prefix"]

    def test_enforce_refuses_a_saturated_row(self):
        profile = RouteProfile.of(RoutingSettings(saturation="enforce", saturation_waiting=2))
        meter = SpyMeter()
        with pytest.raises(Saturated):
            RouteChooser(model="m").choose(_row("a/1", "b/1", profile=profile),
                                           _counts(a=6, b=7), RouteRequest(), meter)
        assert meter.calls == [("saturated", "refused")]
