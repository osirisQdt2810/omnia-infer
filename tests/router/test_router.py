"""``Router``: built from ``[routing]`` by name; filters, then weighted scorers, then a picker;
each route counted with the reason that decided it; affinity that follows prefixes and
sessions without piling every request onto one replica; saturation shadowed or enforced."""

from __future__ import annotations

import dataclasses
import random

import pytest

from omnia_infer.core.contracts.admission.refusals import Saturated
from omnia_infer.core.errors import ConfigError
from omnia_infer.core.home.tables import RoutingSettings
from omnia_infer.router import Candidate, Router, RouteRequest
from omnia_infer.router.base import FILTERS, PICKERS, SCORERS

DEFAULTS = RoutingSettings()
LOAD_ONLY = RoutingSettings(filters=(), scorers=(("load", 1.0),))


class SpyMeter:
    """A ``RouteMeter`` recording every call."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def routed(self, reason: str) -> None:
        self.calls.append(("routed", reason))

    def prefix_chunks(self, matched: int, missed: int) -> None:
        self.calls.append(("prefix_chunks", matched, missed))

    def prefix_blocks(self, matched: int, missed: int) -> None:
        self.calls.append(("prefix_blocks", matched, missed))

    def saturated(self, action: str) -> None:
        self.calls.append(("saturated", action))

    def reasons(self) -> list[str]:
        return [call[1] for call in self.calls if call[0] == "routed"]


def _candidates(*loads, limit=12, keys=None):
    keys = keys or [f"r{i}/1" for i in range(len(loads))]
    return [Candidate(key, load=load, waiting=max(0, load - limit), limit=limit)
            for key, load in zip(keys, loads, strict=True)]


def _router(settings=DEFAULTS, **kwargs) -> Router:
    return Router.from_settings(settings, model="m", **kwargs)


class TestFromSettings:
    @pytest.mark.parametrize("settings, said", [
        (RoutingSettings(filters=("nope",)), "unknown router filter 'nope'; known: "
                                             + ", ".join(FILTERS.names())),
        (RoutingSettings(scorers=(("nope", 1.0),)),
         "known: " + ", ".join(SCORERS.names())),
        (RoutingSettings(picker="nope"), "known: " + ", ".join(PICKERS.names())),
        (RoutingSettings(scorers=(("load", 0.0),)), "needs a scorer with a weight above 0"),
        (RoutingSettings(scorers=()), "needs a scorer"),
        (RoutingSettings(saturation="loud"), "saturation must be one of"),
    ])
    def test_what_cannot_be_built_is_a_config_error(self, settings, said):
        with pytest.raises(ConfigError, match=said):
            Router.from_settings(settings, model="m")

    def test_a_key_error_inside_a_plugin_is_not_an_unknown_name(self, monkeypatch):
        from omnia_infer.router.pickers.max_score.picker import MaxScorePicker

        def broken(self):
            raise KeyError("inside")

        monkeypatch.setattr(MaxScorePicker, "__init__", broken)
        with pytest.raises(KeyError, match="inside"):
            Router.from_settings(DEFAULTS, model="m")

    def test_a_scorer_of_weight_zero_is_dropped(self):
        router = _router(RoutingSettings(scorers=(("prefix", 0.0), ("load", 1.0))))
        assert [scorer.registry_name for scorer, _weight in router._scorers] == ["load"]

    def test_round_robin_needs_no_scorer(self):
        _router(RoutingSettings(scorers=(), picker="round_robin"))

    def test_read_is_route_request_of(self):
        assert Router.read(b"", {"X-Session-Id": "s"}) == RouteRequest.of(b"", {"X-Session-Id":
                                                                              "s"})


def test_load_only_with_no_filter_is_the_least_loaded_with_ties_to_the_first():
    """0.11's pick, as a property over random loads."""
    rng = random.Random(7)
    router = _router(LOAD_ONLY)
    for _ in range(500):
        loads = [rng.randrange(6) for _ in range(rng.randrange(1, 5))]
        candidates = _candidates(*loads)
        chosen = router.route(RouteRequest(), candidates, SpyMeter())
        assert chosen == candidates[loads.index(min(loads))].key


class TestTheReason:
    def test_one_candidate_is_only(self):
        meter = SpyMeter()
        assert _router().route(RouteRequest(), _candidates(5), meter) == "r0/1"
        assert meter.reasons() == ["only"]

    def test_a_filter_that_leaves_one_names_itself(self):
        meter = SpyMeter()
        assert _router().route(RouteRequest(), _candidates(12, 3), meter) == "r1/1"
        assert meter.reasons() == ["free_slot"]

    def test_equal_totals_are_a_tie_to_the_first(self):
        meter = SpyMeter()
        assert _router().route(RouteRequest(), _candidates(2, 2), meter) == "r0/1"
        assert meter.reasons() == ["tie"]

    def test_the_scorer_that_set_the_winner_furthest_ahead(self):
        router, meter = _router(), SpyMeter()
        router.memory.prefixes.add("r1/1", [1, 2])
        assert router.route(RouteRequest(chunks=(1, 2)), _candidates(0, 1), meter) == "r1/1"
        assert router.route(RouteRequest(chunks=(5, 6)), _candidates(1, 0), meter) == "r1/1"
        assert meter.reasons() == ["prefix", "load"]

    def test_a_picker_that_ignores_scores_names_itself(self):
        router, meter = _router(RoutingSettings(filters=(), picker="round_robin")), SpyMeter()
        chosen = [router.route(RouteRequest(), _candidates(0, 9), meter) for _ in range(3)]
        assert chosen == ["r0/1", "r1/1", "r0/1"]
        assert meter.reasons() == ["round_robin"] * 3

    def test_a_filter_that_keeps_none_is_ignored(self):
        class KeepsNone:
            registry_name = "keeps_none"

            def keep(self, request, candidates, memory):
                return []

        router = _router(LOAD_ONLY)
        router._filters = [KeepsNone()]
        assert router.route(RouteRequest(), _candidates(3, 1), SpyMeter()) == "r1/1"


def test_a_repeated_prefix_sticks_to_its_replica():
    router, meter = _router(), SpyMeter()
    first = router.route(RouteRequest(chunks=(1, 2, 3)), _candidates(1, 0), meter)
    assert first == "r1/1"
    assert router.route(RouteRequest(chunks=(1, 2, 3, 4)), _candidates(1, 2), meter) == "r1/1"
    assert meter.calls[-2] == ("prefix_chunks", 3, 1)


def test_a_session_returns_to_its_replica():
    """With equal weights a session outweighs a load difference that is not the widest (the
    load scorer is min-max scaled); on equal loads it beats the tie to the first."""
    router, meter = _router(), SpyMeter()
    request = RouteRequest(session="s")
    assert router.route(request, _candidates(1, 0, 2), meter) == "r1/1"
    assert router.route(request, _candidates(2, 2, 2), meter) == "r1/1"
    assert router.route(request, _candidates(0, 1, 2), meter) == "r1/1"
    assert meter.reasons() == ["load", "session", "session"]


def test_one_shared_prefix_spills_over_past_the_slack_then_balances():
    """Every request shares one system prompt and none ends: it sticks to the first replica
    until that one is more than the slack ahead, then the second learns it too."""
    router, meter = _router(), SpyMeter()
    loads = {"r0/1": 0, "r1/1": 0}
    sent = []
    for _ in range(20):
        candidates = _candidates(*loads.values(), limit=64)
        key = router.route(RouteRequest(chunks=(7, 8)), candidates, meter)
        loads[key] += 1
        sent.append(key)
    assert sent[:5] == ["r0/1"] * 5
    assert sent[5] == "r1/1" and meter.reasons()[5] == "balanced"
    assert abs(loads["r0/1"] - loads["r1/1"]) <= 4


def test_a_new_generation_inherits_nothing():
    router = _router()
    router.route(RouteRequest(chunks=(1,), session="s"), _candidates(0, 1), SpyMeter())
    meter = SpyMeter()
    renewed = _candidates(1, 0, keys=["r0/2", "r1/1"])
    assert router.route(RouteRequest(chunks=(1,), session="s"), renewed, meter) == "r1/1"
    assert ("prefix_chunks", 0, 1) in meter.calls
    assert router.memory.prefixes.run("r0/1", [1]) == 0


class TestSaturation:
    def test_enforce_refuses_and_remembers_nothing(self):
        router = _router(RoutingSettings(saturation="enforce", saturation_waiting=2))
        meter = SpyMeter()
        with pytest.raises(Saturated, match="every replica of 'm'") as refused:
            router.route(RouteRequest(chunks=(1,), session="s"), _candidates(14, 15), meter)
        assert refused.value.retry_after == 5
        assert meter.calls == [("saturated", "refused")]
        assert router.memory.prefixes.run("r0/1", [1]) == 0
        assert router.memory.sessions.owner("s") is None

    def test_shadow_counts_and_still_routes(self):
        router = _router(RoutingSettings(saturation_waiting=2))
        meter = SpyMeter()
        assert router.route(RouteRequest(), _candidates(14, 15), meter) == "r0/1"
        assert meter.calls[0] == ("saturated", "shadow")


def test_the_meter_hears_each_route_in_order():
    router, meter = _router(), SpyMeter()
    router.route(RouteRequest(chunks=(1, 2)), _candidates(0, 0), meter)
    router.route(RouteRequest(), _candidates(0, 0), meter)
    assert meter.calls == [("prefix_chunks", 0, 2), ("routed", "tie"), ("routed", "tie")]


def test_no_candidate_is_an_error():
    with pytest.raises(ValueError):
        _router().route(RouteRequest(), [], SpyMeter())


class TestAFullRoom:
    """A candidate whose waiting room is full is never chosen while another has room
    (0.13.1), whatever the profile; with every room full the pick is as before, and the
    candidate it names refuses the request."""

    @staticmethod
    def _full_first(*loads):
        first, *rest = _candidates(*loads)
        return [dataclasses.replace(first, queue_full=True), *rest]

    @pytest.mark.parametrize("settings", [
        DEFAULTS, LOAD_ONLY, RoutingSettings(filters=(), scorers=(("prefix", 1.0),)),
        RoutingSettings(scorers=(), picker="round_robin"),
    ], ids=["default", "load-only", "prefix-only", "round-robin"])
    def test_it_is_passed_over_even_when_affinity_points_to_it(self, settings):
        router, meter = _router(settings), SpyMeter()
        router.memory.prefixes.add("r0/1", [1, 2])
        candidates = self._full_first(20, 24, 22)
        for _ in range(3):
            assert router.route(RouteRequest(chunks=(1, 2)), candidates, meter) != "r0/1"

    def test_the_one_left_with_room_is_counted_as_room(self):
        router, meter = _router(), SpyMeter()
        router.memory.prefixes.add("r0/1", [1])
        assert router.route(RouteRequest(chunks=(1,)), self._full_first(20, 23), meter) == "r1/1"
        assert meter.reasons() == ["room"]

    def test_with_every_room_full_it_routes_as_before(self):
        router, meter = _router(), SpyMeter()
        router.memory.prefixes.add("r1/1", [1])
        candidates = [dataclasses.replace(c, queue_full=True) for c in _candidates(20, 22)]
        assert router.route(RouteRequest(chunks=(1,)), candidates, meter) == "r1/1"

    def test_saturation_still_judges_every_replica(self):
        router = _router(RoutingSettings(saturation="enforce", saturation_waiting=2))
        with pytest.raises(Saturated):
            router.route(RouteRequest(), self._full_first(30, 15), SpyMeter())


# --- 0.17: the engines' own index (D25) ----------------------------------------------------------
BLOCKS = (11, 12, 13, 14)
PRE_KV = RoutingSettings(scorers=(("prefix", 2.0), ("session", 1.0), ("load", 1.0)))
WITH_KV_ROOM = RoutingSettings(scorers=(("prefix", 2.0), ("session", 1.0), ("load", 1.0),
                                        ("kv_room", 0.5)))


def _live(router, *keys, held=None):
    for key in keys:
        router.memory.kv.reset(key, 16)
    for key, blocks in (held or {}).items():
        router.memory.kv.stored(key, blocks, 1)


class TestPrecise:
    def test_a_precise_route_predicts_counts_and_speculates(self):
        router = Router.from_settings(DEFAULTS)
        _live(router, "r0/1", "r1/1", held={"r1/1": BLOCKS[:2]})
        meter = SpyMeter()
        request = RouteRequest(blocks=BLOCKS, block_tokens=16)
        assert router.route(request, _candidates(0, 0), meter) == "r1/1"
        assert ("prefix_blocks", 2, 2) in meter.calls
        assert router.last_predicted_tokens == 32
        assert router.memory.kv.run("r1/1", BLOCKS) == (4, 4.0)  # the rest is speculative

    def test_a_burst_sharing_a_new_prefix_follows_the_first_pick(self):
        router = Router.from_settings(DEFAULTS)
        _live(router, "r0/1", "r1/1")
        request = RouteRequest(blocks=BLOCKS, block_tokens=16)
        picks = [router.route(request, _candidates(i, 0), SpyMeter()) for i in range(3)]
        assert picks == ["r0/1"] * 3  # within balanced's slack, before any event

    def test_with_nothing_live_it_predicts_nothing(self):
        router = Router.from_settings(DEFAULTS)
        meter = SpyMeter()
        router.route(RouteRequest(blocks=BLOCKS, block_tokens=16), _candidates(0, 0), meter)
        assert router.last_predicted_tokens is None
        assert not any(call[0] == "prefix_blocks" for call in meter.calls)
        assert router.memory.kv.any_live() is False


def test_oracle_with_no_engine_gauges_or_events_kv_room_changes_nothing():
    """kv_room abstains and nothing is live: a profile with it chooses exactly as 0.16's
    default (prefix 2, session 1, load 1), reason and all, over 500 seeded workloads."""
    rng = random.Random(17)
    prompts = ["", "a" * 1100, "a" * 600 + "b" * 600, "c" * 2100]
    for _case in range(500):
        new, old = Router.from_settings(WITH_KV_ROOM), Router.from_settings(PRE_KV)
        n = rng.randint(2, 4)
        for _step in range(rng.randint(1, 10)):
            loads = [rng.randint(0, 16) for _ in range(n)]
            body = ('{"prompt": "%s"}' % rng.choice(prompts)).encode()
            headers = {"x-session-id": f"s{rng.randrange(3)}"} if rng.random() < 0.5 else {}
            request = RouteRequest.of(body, headers)
            candidates = _candidates(*loads)
            a, b = SpyMeter(), SpyMeter()
            assert new.route(request, candidates, a) == old.route(request, candidates, b)
            assert a.calls == b.calls


class TestScorersBuiltForTheProfile:
    """0.19: each scorer is built by ``Scorer.of(settings)`` (``kv_overlap`` takes the
    profile's credit), and asked whether it abstains with the request and the memory."""

    def test_a_scorer_takes_the_profiles_settings(self):
        settings = RoutingSettings(scorers=(("kv_overlap", 1.0), ("load", 1.0)),
                                   overlap_credit=0.5)
        router = Router.from_settings(settings)
        assert router._scorers[0][0].credit == 0.5

    def test_abstains_sees_the_request_and_the_memory(self):
        from omnia_infer.router.base import Scorer

        seen = []

        class Watching(Scorer):
            registry_name = "watching"

            def abstains(self, request, candidates, memory):
                seen.append((request, len(candidates), memory))
                return True

            def score(self, request, candidates, memory):
                raise AssertionError("an abstaining scorer is never asked")

        from omnia_infer.router.base import PICKERS
        from omnia_infer.router.saturation import SaturationDetector

        router = Router([], [(Watching(), 1.0)], PICKERS.get("max_score")(),
                        SaturationDetector("off", 8))
        request = RouteRequest(chunks=(1,))
        router.route(request, [Candidate("a/1", 0, 0, 4), Candidate("b/1", 0, 0, 4)],
                     SpyMeter())
        assert seen == [(request, 2, router.memory)]
