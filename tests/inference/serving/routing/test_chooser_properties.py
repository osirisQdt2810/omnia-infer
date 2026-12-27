"""``RouteChooser``'s properties over seeded random rows and requests (500 cases each): it is
deterministic; a row read back from the wire (unknown fields added) chooses the same; fields
that are not part of a decision never change one (an engine's KV usage only through
``kv_room``); it never chooses a replica that is not READY,
not in the row, or a full room while another has room; and over the same candidates it
chooses exactly as 0.14's ``Router`` (or, with no profile, its least-loaded pick) did."""

from __future__ import annotations

import dataclasses
import json
import random

import pytest

from omnia_infer.core.home.tables import RoutingSettings
from omnia_infer.inference.serving.routing import (
    Candidate,
    ReplicaCount,
    RouteChooser,
    Router,
    RouteRequest,
    Saturated,
)
from omnia_infer.inference.serving.routing.table.routes import (
    ROUTING_WIRE,
    AdmissionLimits,
    ModelRoutes,
    ReplicaGauges,
    RouteProfile,
    RouteReplica,
    RouteState,
)
from tests.inference.serving.routing.test_router import SpyMeter

CASES = 500
PROFILES = (
    None,
    RoutingSettings(),
    RoutingSettings(filters=(), scorers=(("load", 1.0),)),
    RoutingSettings(filters=("free_slot",), scorers=(("prefix", 1.0), ("session", 1.0))),
    RoutingSettings(picker="round_robin"),
    RoutingSettings(saturation="enforce", saturation_waiting=2),
)
PROMPTS = ["", "a" * 1100, "a" * 600 + "b" * 600, "c" * 2100, "a" * 1100 + "d" * 900]


def _request(rng: random.Random) -> RouteRequest:
    body = json.dumps({"prompt": rng.choice(PROMPTS)}).encode()
    headers = {"x-session-id": f"s{rng.randrange(3)}"} if rng.random() < 0.5 else {}
    return RouteRequest.of(body, headers)


def _case(rng: random.Random, limit: int = 4):
    """A row of 1..4 replicas, the gateway's counts, and a sequence of requests."""
    settings = rng.choice(PROFILES)
    n = rng.randint(1, 4)
    states = [RouteState.READY if rng.random() < 0.85 else RouteState.STARTING
              for _ in range(n)]
    replicas = tuple(RouteReplica(f"r{i}/{rng.randint(1, 3)}", s) for i, s in enumerate(states))
    row = ModelRoutes("m", "gpu", "text", "vllm", 4,
                      RouteProfile.of(settings) if settings else None,
                      AdmissionLimits(limit, 8, 30.0, 300.0), replicas=replicas)
    steps = []
    for _ in range(rng.randint(1, 12)):
        counts = {}
        for replica in replicas:
            if rng.random() < 0.9:
                load = rng.randint(0, 2 * limit + 4)
                counts[replica.key] = ReplicaCount(load, max(0, load - limit),
                                                   rng.random() < 0.15)
        steps.append((counts, _request(rng)))
    return row, steps


def _replay(chooser: RouteChooser, row: ModelRoutes, steps) -> list:
    out = []
    for counts, request in steps:
        meter = SpyMeter()
        try:
            out.append((chooser.choose(row, counts, request, meter), meter.calls))
        except Saturated:
            out.append(("saturated", meter.calls))
    return out


def _seeds():
    return range(CASES)


def _cases():
    rng = random.Random(20261210)
    return [_case(rng) for _ in _seeds()]


@pytest.fixture(scope="module")
def cases():
    return _cases()


def test_determinism(cases):
    for row, steps in cases:
        assert _replay(RouteChooser(model="m"), row, steps) \
            == _replay(RouteChooser(model="m"), row, steps)


def _with_unknown_fields(data):
    if isinstance(data, dict):
        return {**{k: _with_unknown_fields(v) for k, v in data.items()}, "future_field": 7}
    if isinstance(data, list):
        return [_with_unknown_fields(v) for v in data]
    return data


def test_a_row_read_back_from_the_wire_chooses_the_same(cases):
    for row, steps in cases:
        data = _with_unknown_fields(ROUTING_WIRE.encode(row))
        read = ROUTING_WIRE.loads(ModelRoutes, json.dumps(data).encode())
        assert read == row
        assert _replay(RouteChooser(model="m"), read, steps) \
            == _replay(RouteChooser(model="m"), row, steps)


def test_irrelevant_fields_never_change_a_choice(cases):
    rng = random.Random(7)
    for row, steps in cases:
        noisy = dataclasses.replace(row, kind="x", engine="y", max_replicas=9, replicas=tuple(
            dataclasses.replace(r, node=f"n{rng.randrange(9)}", device="nvidia:3",
                                device_kind="nvidia", base_url="http://127.0.0.1:1",
                                proxied=rng.random() < 0.5,
                                gauges=ReplicaGauges(rng.randrange(9), None, None))
            for r in row.replicas))
        assert _replay(RouteChooser(model="m"), noisy, steps) \
            == _replay(RouteChooser(model="m"), row, steps)


def test_kv_usage_counts_only_through_kv_room(cases):
    """0.17: an engine's KV usage is read only by the ``kv_room`` scorer: a profile without
    it chooses the same whatever the gauges say."""
    rng = random.Random(11)
    for row, steps in cases:
        if row.profile is None or any(s.name == "kv_room" for s in row.profile.scorers):
            continue
        gauged = dataclasses.replace(row, replicas=tuple(
            dataclasses.replace(r, gauges=ReplicaGauges(None, None, rng.random()))
            for r in row.replicas))
        assert _replay(RouteChooser(model="m"), gauged, steps) \
            == _replay(RouteChooser(model="m"), row, steps)


def test_safety(cases):
    """With a profile (a row with no profile is a one-replica pool's: 0.14's least-loaded pick,
    the oracle below)."""
    for row, steps in cases:
        if row.profile is None:
            continue
        chooser = RouteChooser(model="m")
        ready = {r.key for r in row.replicas if r.state is RouteState.READY}
        for counts, request in steps:
            try:
                key = chooser.choose(row, counts, request, SpyMeter())
            except Saturated:
                continue
            held = ready & set(counts)
            if not held:
                assert key is None
                continue
            assert key in held
            if any(not counts[k].queue_full for k in held):
                assert not counts[key].queue_full


def test_oracle_the_choice_of_0_14(cases):
    """The chooser over the row chooses what 0.14's pool did over the same candidates: its
    ``Router`` with a profile, else the least loaded, ties to the first."""
    for row, steps in cases:
        chooser = RouteChooser(model="m")
        router = Router.from_settings(row.profile.settings(), model="m") if row.profile else None
        for counts, request in steps:
            running = [r.key for r in row.replicas
                       if r.state is RouteState.READY and r.key in counts]
            if not running:
                assert chooser.choose(row, counts, request, SpyMeter()) is None
                continue
            got = want = None
            try:
                got = chooser.choose(row, counts, request, SpyMeter())
            except Saturated:
                got = "saturated"
            if router is None:
                loads = [counts[k].load for k in running]
                want = running[loads.index(min(loads))]
            else:
                candidates = [Candidate(k, counts[k].load, counts[k].waiting, 4,
                                        queue_full=counts[k].queue_full) for k in running]
                try:
                    want = router.route(request, candidates, SpyMeter())
                except Saturated:
                    want = "saturated"
            assert got == want
