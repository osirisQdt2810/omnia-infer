"""``WorkerPool``: one start shared by every request waiting for it, bounded by the waiting room
and ``load_wait_seconds``; a draining pool holds new requests at its door."""

from __future__ import annotations

import asyncio

import pytest

from omnia_infer.inference.engines.launch import WorkerLaunch
from omnia_infer.inference.serving.replicas.pool import WorkerPool
from omnia_infer.inference.serving.replicas.request_queue import LoadTimeout, QueueFull
from omnia_infer.inference.serving.scheduling.placement import Seat
from tests.helpers import FakeWorkers, gpu, until


class CountingPlace:
    """A placement that hands out ``nvidia:0``, or fails, counting how often it is asked."""

    def __init__(self, error=None):
        self.calls = 0
        self.error = error

    async def __call__(self):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return Seat(gpu(0))


def _pool(tmp_path, **kwargs):
    return WorkerPool("m", 1000, tmp_path, launch_factory=lambda port, device, offload: None,
                      **kwargs)


async def test_requests_arriving_while_it_starts_wait_for_that_one_start(tmp_path, monkeypatch):
    fakes = FakeWorkers(monkeypatch)
    fakes.hold(fakes.ready, "m")
    pool, place = _pool(tmp_path, max_concurrency=4), CountingPlace()
    requests = [asyncio.create_task(pool.forward(place, "POST", "/x", b"", {}))
                for _ in range(3)]
    await until(lambda: fakes.launched)
    assert all(not r.done() for r in requests)
    fakes.ready["m"].set()
    answers = await asyncio.gather(*requests)
    assert [response for response, _worker in answers] == ["m on nvidia:0"] * 3
    assert place.calls == 1 and fakes.models_launched() == ["m"]


async def test_a_failed_start_reaches_every_waiter(tmp_path, monkeypatch):
    FakeWorkers(monkeypatch)
    pool, place = _pool(tmp_path), CountingPlace(error=RuntimeError("no device"))
    results = await asyncio.gather(*(pool.forward(place, "POST", "/x", b"", {})
                                    for _ in range(3)), return_exceptions=True)
    assert [str(r) for r in results] == ["no device"] * 3
    assert place.calls == 1


async def test_after_a_failed_start_the_next_request_starts_it_again(tmp_path, monkeypatch):
    FakeWorkers(monkeypatch)
    pool, place = _pool(tmp_path), CountingPlace(error=RuntimeError("no device"))
    with pytest.raises(RuntimeError):
        await pool.forward(place, "POST", "/x", b"", {})
    place.error = None
    response, _worker = await pool.forward(place, "POST", "/x", b"", {})
    assert response == "m on nvidia:0" and place.calls == 2


async def test_beyond_the_waiting_room_a_request_is_queue_full(tmp_path, monkeypatch):
    fakes = FakeWorkers(monkeypatch)
    fakes.hold(fakes.ready, "m")
    pool, place = _pool(tmp_path), CountingPlace()
    first = asyncio.create_task(pool.forward(place, "POST", "/x", b"", {}))
    await until(lambda: fakes.launched)
    pool._queues[0].depth = 1
    with pytest.raises(QueueFull):
        await pool.forward(place, "POST", "/x", b"", {})
    fakes.ready["m"].set()
    await first


async def test_a_start_slower_than_the_load_wait_is_a_load_timeout_and_goes_on(tmp_path,
                                                                                monkeypatch):
    fakes = FakeWorkers(monkeypatch)
    fakes.hold(fakes.ready, "m")
    pool, place = _pool(tmp_path), CountingPlace()
    pool.load_wait_seconds = 0.05
    with pytest.raises(LoadTimeout):
        await pool.forward(place, "POST", "/x", b"", {})
    fakes.ready["m"].set()
    await until(lambda: pool.running() and not pool.workers[0].starting)
    response, _worker = await pool.forward(place, "POST", "/x", b"", {})
    assert response == "m on nvidia:0" and place.calls == 1


async def test_no_seat_within_the_load_wait_is_a_load_timeout(tmp_path, monkeypatch):
    FakeWorkers(monkeypatch)
    pool = _pool(tmp_path)
    pool.load_wait_seconds = 0.05

    async def never():
        await asyncio.Event().wait()

    with pytest.raises(LoadTimeout):
        await pool.forward(never, "POST", "/x", b"", {})
    await until(lambda: not pool.workers[0].starting)


async def test_a_draining_pool_holds_a_new_request_at_its_door(tmp_path, monkeypatch):
    fakes = FakeWorkers(monkeypatch)
    pool, place = _pool(tmp_path), CountingPlace()
    await pool.forward(place, "POST", "/x", b"", {})
    pool.drain()
    held = asyncio.create_task(pool.forward(place, "POST", "/x", b"", {}))
    await asyncio.sleep(0.05)
    assert not held.done() and pool.busy() == 0
    await pool.workers[0].unload("making room")
    pool.undrain()
    response, _worker = await held
    assert response == "m on nvidia:0"
    assert fakes.models_launched() == ["m", "m"] and place.calls == 2


async def test_a_streamed_reply_keeps_it_busy_and_from_the_idle_reaper(tmp_path, monkeypatch):
    FakeWorkers(monkeypatch)
    pool = _pool(tmp_path)
    changes = []
    pool.watch(lambda: changes.append("changed"))
    _response, worker = await pool.forward(CountingPlace(), "POST", "/x", b"", {})
    worker.streams += 1  # as send() counts a text/event-stream reply
    assert pool.busy() == 1
    assert not await pool.stop_if_idle(0)
    worker.finish_stream()
    assert pool.busy() == 0 and changes[-1] == "changed"
    assert await pool.stop_if_idle(0)


class TestTheWaitsItRecords:
    """Each wait a request goes through is observed under its stage: ``load`` on a cold
    start, ``slot`` on every request, ``door`` while the pool drains."""

    @staticmethod
    def _stages(pool) -> dict[str, float]:
        return {dict(labels)["stage"]: value
                for name, labels, value in pool.meter._metrics.queue_wait.series()
                if name.endswith("_count")}

    async def test_a_cold_start_waits_for_the_load_then_every_request_for_a_slot(self, tmp_path,
                                                                                monkeypatch):
        FakeWorkers(monkeypatch)
        pool, place = _pool(tmp_path), CountingPlace()
        await pool.forward(place, "POST", "/x", b"", {})
        await pool.forward(place, "POST", "/x", b"", {})
        assert self._stages(pool) == {"load": 1, "slot": 2}

    async def test_a_request_held_at_the_door_records_its_wait_there(self, tmp_path,
                                                                     monkeypatch):
        FakeWorkers(monkeypatch)
        pool, place = _pool(tmp_path), CountingPlace()
        await pool.forward(place, "POST", "/x", b"", {})
        pool.drain()
        held = asyncio.create_task(pool.forward(place, "POST", "/x", b"", {}))
        await until(lambda: pool.waiting() == 1)
        pool.undrain()
        await held
        assert self._stages(pool) == {"load": 1, "slot": 2, "door": 1}
        assert pool.waiting() == 0


async def test_waiting_counts_requests_for_a_slot_and_for_the_start(tmp_path, monkeypatch):
    fakes = FakeWorkers(monkeypatch)
    fakes.hold(fakes.ready, "m")
    pool, place = _pool(tmp_path, max_concurrency=1), CountingPlace()
    requests = [asyncio.create_task(pool.forward(place, "POST", "/x", b"", {}))
                for _ in range(2)]
    await until(lambda: pool.waiting() == 2)
    fakes.hold(fakes.reply, "m")
    fakes.ready["m"].set()
    await until(lambda: pool.in_flight() == 1 and pool.waiting() == 1)
    fakes.reply["m"].set()
    await asyncio.gather(*requests)
    assert pool.waiting() == 0 and pool.in_flight() == 0


class TestWhatAReplicaHolds:
    """``on_device_mib``: what its launch says it holds (vLLM's share of the card), else the
    declared need less the share it offloads."""

    async def test_its_launch_wins(self, tmp_path, monkeypatch):
        FakeWorkers(monkeypatch)
        pool = WorkerPool("m", 10000, tmp_path, launch_factory=lambda port, device, offload:
                          WorkerLaunch(argv=("vllm",), device_mib=21600))
        _response, worker = await pool.forward(CountingPlace(), "POST", "/x", b"", {})
        assert pool.on_device_mib(worker) == 21600

    async def test_else_the_need_less_its_offload(self, tmp_path, monkeypatch):
        FakeWorkers(monkeypatch)
        pool = WorkerPool("m", 10000, tmp_path, launch_factory=lambda port, device, offload:
                          WorkerLaunch(argv=("llama-server",)))
        _response, worker = await pool.forward(CountingPlace(), "POST", "/x", b"", {})
        worker.offload = 0.25
        assert pool.on_device_mib(worker) == 7500
