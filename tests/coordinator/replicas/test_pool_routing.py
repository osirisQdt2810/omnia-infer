"""``ReplicaPool`` with a routing profile: its chooser chooses among the running replicas (by
prefix, here), scale-out is still counted before it routes, a refusal of a saturated pool reaches
the caller, and ``forward`` hands the chooser what it read of the request. Without one, the request
is never parsed."""

from __future__ import annotations

import json

import pytest

from omnia_infer.coordinator.replicas.pool import ReplicaPool
from omnia_infer.core.contracts.admission.refusals import Saturated
from omnia_infer.core.home.tables import RoutingSettings
from omnia_infer.router import RouteChooser, RouteRequest
from tests.coordinator.replicas.test_pool import CountingPlace
from tests.fakes.asking import to_pool
from tests.helpers import FakeRuns, until


def _body(prefix: str) -> bytes:
    return json.dumps({"model": "m", "messages": [{"role": "system", "content": prefix * 1200},
                                                  {"role": "user", "content": "hi"}]}).encode()


def _pool(tmp_path, settings=None, **kwargs) -> ReplicaPool:
    return ReplicaPool("m", 1000, launch_factory=lambda port, device, offload: None,
                      max_replicas=3, routing=settings or RoutingSettings(), **kwargs)


async def _two_running(pool: ReplicaPool) -> None:
    for index in range(2):
        replica, _queue = pool._new_replica()
        replica.begin(CountingPlace(index=index), pool.load_wait_seconds)
        await replica.started()


async def test_the_router_sends_a_prefix_back_to_the_replica_holding_it(tmp_path, monkeypatch):
    FakeRuns(monkeypatch)
    pool = _pool(tmp_path, max_concurrency=8)
    await _two_running(pool)
    _response, first = await to_pool(pool, CountingPlace(), "POST", "/x", _body("a"), {})
    assert first is pool.replicas[0]
    first.streams = 2  # busier than the other now
    _response, again = await to_pool(pool, CountingPlace(), "POST", "/x", _body("a"), {})
    _response, other = await to_pool(pool, CountingPlace(), "POST", "/x", _body("b"), {})
    assert again is pool.replicas[0] and other is pool.replicas[1]


async def test_scale_out_still_starts_a_spare_when_the_router_picks_a_busier_replica(
        tmp_path, monkeypatch):
    FakeRuns(monkeypatch)
    pool = _pool(tmp_path, max_concurrency=1)
    pool.scale_out_after_seconds = 0.0
    await _two_running(pool)
    request = RouteChooser.read(_body("a"), {})
    pool.chooser.memory.prefixes.add(pool.run_key(pool.replicas[0]), request.chunks)
    pool.replicas[0].streams, pool.replicas[1].streams = 2, 1
    spare = CountingPlace(index=2)
    for _ in range(2):
        replica, _queue = await pool.pick(CountingPlace(), spare, request)
        assert replica is pool.replicas[0], "the prefix holder, though not the least loaded"
    await until(lambda: spare.calls == 1 and len(pool.replicas) == 3)


async def test_a_saturated_pool_is_refused_after_the_scale_out_window_opened(tmp_path,
                                                                              monkeypatch):
    FakeRuns(monkeypatch)
    pool = _pool(tmp_path, RoutingSettings(saturation="enforce", saturation_waiting=1),
                 max_concurrency=1)
    await _two_running(pool)
    for queue in pool._queues:
        queue._waiting = 1
    with pytest.raises(Saturated):
        await pool.pick(CountingPlace(), CountingPlace(index=2), RouteRequest())
    assert pool._saturated_since is not None


async def test_forward_hands_the_chooser_what_it_read(tmp_path, monkeypatch):
    FakeRuns(monkeypatch)
    read = RouteRequest(chunks=(1, 2), session="s")

    class SpyChooser(RouteChooser):
        def __init__(self):
            super().__init__(model="m")
            self.seen = []

        def read(self, body, headers):
            self.seen.append(("read", body, headers))
            return read

        def choose(self, routes, counts, request, meter):
            self.seen.append(("route", request, list(counts)))
            return super().choose(routes, counts, request, meter)

    spy = SpyChooser()
    pool = ReplicaPool("m", 1000, launch_factory=lambda port, device, offload: None,
                      max_replicas=2, routing=RoutingSettings())
    pool.chooser = spy
    await to_pool(pool, CountingPlace(), "POST", "/x", b"cold", {})  # starts it: not read
    assert spy.seen == []
    await to_pool(pool, CountingPlace(), "POST", "/x", b"body", {"h": "v"})
    key = pool.run_key(pool.replicas[0])
    assert spy.seen == [("read", b"body", {"h": "v"}), ("route", read, [key])]
    assert key.endswith("/1")


async def test_without_a_router_the_body_is_never_read(tmp_path, monkeypatch):
    FakeRuns(monkeypatch)

    def never(cls, body, headers):
        raise AssertionError("read without a router")

    monkeypatch.setattr(RouteRequest, "of", classmethod(never))
    pool = ReplicaPool("m", 1000, launch_factory=lambda port, device, offload: None)
    for _ in range(2):
        response, _replica = await to_pool(pool, CountingPlace(), "POST", "/x", _body("a"), {})
        assert response == "m on nvidia:0"
