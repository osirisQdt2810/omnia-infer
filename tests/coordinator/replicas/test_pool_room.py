"""``WorkerPool`` with a routing profile refuses a request (``queue_full``) only when the model's
TOTAL room is full: a replica whose own waiting room is full is never chosen while another one
still has room, however strongly affinity pulls toward it (0.13.1; before it, one shared prompt
sent requests to the replica holding its prefix until that replica's room refused them, with the
other replica's room half empty)."""

from __future__ import annotations

import asyncio
import json

import pytest

from omnia_infer.coordinator.replicas.pool import WorkerPool
from omnia_infer.core.contracts.admission.refusals import QueueFull
from omnia_infer.core.home.tables import RoutingSettings
from omnia_infer.router import RouteChooser
from tests.coordinator.replicas.test_pool import CountingPlace
from tests.helpers import FakeWorkers, until

#: One prompt every request shares: the prefix scorer pulls all of them to one replica.
BODY = json.dumps({"model": "m", "messages": [{"role": "system", "content": "a" * 2400},
                                              {"role": "user", "content": "hi"}]}).encode()


def _pool(tmp_path, settings=None, max_concurrency=1) -> WorkerPool:
    return WorkerPool("m", 1000, tmp_path, launch_factory=lambda port, device, offload: None,
                      max_concurrency=max_concurrency, max_replicas=2,
                      routing=settings or RoutingSettings())


async def _two_running(pool: WorkerPool) -> None:
    for index in range(2):
        worker, _queue = pool._new_replica()
        worker.begin(CountingPlace(index=index), pool.load_wait_seconds)
        await worker.started()


def _capacity(pool: WorkerPool) -> int:
    """What the pool holds at once: every replica's slots and its waiting room."""
    return sum(q.max_concurrency + q.depth for q in pool._queues)


@pytest.mark.parametrize("settings", [
    RoutingSettings(),
    RoutingSettings(filters=(), scorers=(("prefix", 1.0),)),
    RoutingSettings(scorers=(), picker="round_robin"),
], ids=["default", "prefix-only", "round-robin"])
async def test_a_request_is_refused_only_when_every_replica_is_full(tmp_path, monkeypatch,
                                                                    settings):
    fakes = FakeWorkers(monkeypatch)
    fakes.hold(fakes.reply, "m")
    pool = _pool(tmp_path, settings)
    await _two_running(pool)
    capacity = _capacity(pool)
    held = []
    for _ in range(capacity):
        held.append(asyncio.create_task(pool.forward(CountingPlace(), "POST", "/x", BODY, {})))
        # Before 3.12, wait_for takes a slot in a task of its own: one turn of the loop lets a
        # request with a free slot leave the room before the next one counts it.
        await asyncio.sleep(0)
    await until(lambda: pool.in_flight() + pool.waiting() == capacity or
                any(task.done() for task in held))
    assert not any(task.done() for task in held), [t.exception() for t in held if t.done()]
    assert all(q.full for q in pool._queues)
    with pytest.raises(QueueFull):
        await pool.forward(CountingPlace(), "POST", "/x", BODY, {})
    fakes.reply["m"].set()
    assert len(await asyncio.gather(*held)) == capacity


async def test_a_replica_with_a_full_room_is_passed_over_for_one_with_room(tmp_path,
                                                                          monkeypatch):
    fakes = FakeWorkers(monkeypatch)
    fakes.hold(fakes.reply, "m")
    pool = _pool(tmp_path, max_concurrency=4)
    await _two_running(pool)
    first, second = pool._queues
    request = RouteChooser.read(BODY, {})
    pool.chooser.memory.prefixes.add(pool._key(pool.workers[0]), request.chunks)
    first._waiting = first.depth  # its room is full; the other is busier, but has room
    pool.workers[1].streams = 12
    worker, queue = await pool.pick(CountingPlace(), None, request)
    assert worker is pool.workers[1] and queue is second


async def test_one_replica_is_unchanged_its_full_room_refuses(tmp_path, monkeypatch):
    fakes = FakeWorkers(monkeypatch)
    fakes.hold(fakes.reply, "m")
    pool = WorkerPool("m", 1000, tmp_path, launch_factory=lambda port, device, offload: None)
    first = asyncio.create_task(pool.forward(CountingPlace(), "POST", "/x", b"", {}))
    await until(lambda: pool.in_flight() == 1)
    held = [asyncio.create_task(pool.forward(CountingPlace(), "POST", "/x", b"", {}))
            for _ in range(pool._queues[0].depth)]
    await until(lambda: pool.waiting() == pool._queues[0].depth)
    with pytest.raises(QueueFull):
        await pool.forward(CountingPlace(), "POST", "/x", b"", {})
    fakes.reply["m"].set()
    await asyncio.gather(first, *held)


async def test_a_room_full_for_one_tenant_is_open_to_another_under_its_share(tmp_path,
                                                                            monkeypatch):
    """D17 per request (D23): the router sets aside a room that is full for THIS request; a
    tenant under its share may still enter a room another tenant filled."""
    from omnia_infer.coordinator.replicas.fairness import Place
    from omnia_infer.core.contracts.admission.flow import Flow

    fakes = FakeWorkers(monkeypatch)
    fakes.hold(fakes.reply, "m")
    pool = WorkerPool("m", 1000, tmp_path, launch_factory=lambda port, device, offload: None,
                      max_concurrency=4, max_replicas=2, routing=RoutingSettings(),
                      fair_queues=True)
    await _two_running(pool)
    first = pool._queues[0]
    request = RouteChooser.read(BODY, {})
    pool.chooser.memory.prefixes.add(pool._key(pool.workers[0]), request.chunks)
    noisy = Flow("noisy")
    first._waiting = first.depth  # the noisy tenant fills the first room
    first._places.update({Place(noisy, i): None for i in range(first.depth)})
    pool.workers[1].streams = first.depth  # as loaded as the first: affinity decides
    assert first.full_for(noisy) and not first.full_for(Flow("quiet"))
    worker, _queue = await pool.pick(CountingPlace(), None, request, noisy)
    assert worker is pool.workers[1]
    worker, _queue = await pool.pick(CountingPlace(), None, request, Flow("quiet"))
    assert worker is pool.workers[0]
    fakes.reply["m"].set()


class _StreamReply:
    headers = {"content-type": "text/event-stream"}


async def test_a_fair_pool_s_stream_holds_its_slot_until_it_ends(tmp_path, monkeypatch):
    """Tenancy (D23): a streamed reply keeps its slot in a fair room until the stream ends, so
    the engine never holds more streams than the pool admits and the room's order decides when
    a stream starts; a FIFO pool frees it at the reply's headers, as before."""
    from omnia_infer.coordinator.replicas.replica import Worker
    from omnia_infer.core.contracts.admission.flow import Flow

    FakeWorkers(monkeypatch)

    async def send(worker, method, path, body, headers):
        worker.streams += 1
        return _StreamReply()

    monkeypatch.setattr(Worker, "send", send)
    for fair, held in ((True, 1), (False, 0)):
        pool = WorkerPool("m", 1000, tmp_path, launch_factory=lambda p, d, o: None,
                          fair_queues=fair)
        _reply, worker = await pool.forward(CountingPlace(), "POST", "/x", b"", {},
                                            flow=Flow("a") if fair else None)
        queue = pool._queues[0]
        assert queue._streams == held and queue.in_flight == 0
        assert queue._free == (0 if fair else 1)
        worker.finish_stream()
        assert queue._streams == 0 and queue._free == 1
