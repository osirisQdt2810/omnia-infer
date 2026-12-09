"""``WorkerPool.revive``: every replica whose run ended by itself (its agent lost) is started
again at once, the first on ``place`` when no other runs and any other on ``spare``; nothing
while the pool drains, never one already starting; a failed start only logged."""

from __future__ import annotations

import asyncio
import logging

from omnia_infer.inference.serving.replicas.pool import WorkerPool
from omnia_infer.inference.serving.scheduling.placement import Seat
from tests.helpers import FakeWorkers, gpu, until


class Place:
    def __init__(self, index, error=None):
        self.index, self.error, self.calls = index, error, 0

    async def __call__(self):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return Seat(gpu(self.index))


async def _running_pool(tmp_path, replicas=1):
    pool = WorkerPool("m", 1000, tmp_path, launch_factory=lambda port, device, offload: None,
                      max_replicas=replicas)
    for _ in range(replicas):
        worker, _queue = pool._new_replica()
        await worker.load(gpu(0))
    return pool


async def test_the_first_on_place_the_others_on_spare(tmp_path, monkeypatch):
    fakes = FakeWorkers(monkeypatch)
    pool = await _running_pool(tmp_path, replicas=2)
    for worker in pool.workers:
        worker._group.code = -1
    place, spare = Place(3), Place(4)
    assert pool.revive(place, spare) == 2
    await until(lambda: all(w.running for w in pool.workers))
    assert (place.calls, spare.calls) == (1, 1)
    assert [d for _m, d, _o in fakes.launched[-2:]] == ["nvidia:3", "nvidia:4"]


async def test_with_another_running_it_takes_a_spare_or_waits(tmp_path, monkeypatch):
    FakeWorkers(monkeypatch)
    pool = await _running_pool(tmp_path, replicas=2)
    pool.workers[1]._group.code = -1
    place = Place(3)
    assert pool.revive(place) == 0, "no spare: the running one serves meanwhile"
    assert pool.revive(place, Place(4)) == 1 and place.calls == 0


async def test_nothing_while_draining(tmp_path, monkeypatch):
    FakeWorkers(monkeypatch)
    pool = await _running_pool(tmp_path)
    pool.workers[0]._group.code = -1
    pool.drain()
    assert pool.revive(Place(3)) == 0


async def test_a_worker_already_starting_is_skipped(tmp_path, monkeypatch):
    fakes = FakeWorkers(monkeypatch)
    pool = await _running_pool(tmp_path)
    pool.workers[0]._group.code = -1
    fakes.hold(fakes.ready, "m")
    assert pool.revive(Place(3)) == 1
    assert pool.revive(Place(3)) == 0
    fakes.ready["m"].set()


async def test_a_running_or_stopped_worker_is_not_revived(tmp_path, monkeypatch):
    FakeWorkers(monkeypatch)
    pool = await _running_pool(tmp_path, replicas=2)
    await pool.workers[1].unload("idle")
    assert pool.revive(Place(3), Place(4)) == 0


async def test_a_failed_start_is_only_logged(tmp_path, monkeypatch, caplog):
    FakeWorkers(monkeypatch)
    pool = await _running_pool(tmp_path)
    pool.workers[0]._group.code = -1
    changed = []
    pool.watch(lambda: changed.append(1))
    with caplog.at_level(logging.INFO):
        assert pool.revive(Place(3, error=RuntimeError("no room"))) == 1
        await until(lambda: changed)
        await asyncio.sleep(0)
    assert "not started again: no room" in caplog.text
