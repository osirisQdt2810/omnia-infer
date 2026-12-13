"""``WorkerPool.retire``'s properties over seeded random loads (200 cases): no request is ever
chosen onto a retiring replica, and a retiring replica is unloaded only at load 0."""

from __future__ import annotations

import asyncio
import random

from omnia_infer.core.home.tables import RoutingSettings
from omnia_infer.inference.serving.replicas.pool import WorkerPool
from omnia_infer.inference.serving.replicas.worker import Worker
from omnia_infer.inference.serving.routing import RouteRequest
from tests.helpers import FakeWorkers
from tests.inference.serving.replicas.test_pool import CountingPlace

CASES = 200


async def test_never_routed_to_a_retiring_replica_and_unloaded_only_when_idle(tmp_path,
                                                                             monkeypatch):
    FakeWorkers(monkeypatch)
    unloads: list[int] = []
    fake_unload = Worker.unload

    async def counted(worker, reason):
        if worker.running:
            unloads.append(worker.streams)  # its load, the moment it is unloaded
        await fake_unload(worker, reason)

    monkeypatch.setattr(Worker, "unload", counted)
    rng = random.Random(5)
    for _case in range(CASES):
        count = rng.randint(2, 4)
        pool = WorkerPool("m", 1000, tmp_path, launch_factory=lambda *_: None,
                          max_replicas=count, max_concurrency=8, routing=RoutingSettings())
        for index in range(count):
            worker, _queue = pool._new_replica()
            worker.begin(CountingPlace(index=index), pool.load_wait_seconds)
            await worker.started()
        draining = frozenset(f"nvidia:{i}" for i in range(count) if rng.random() < 0.5)
        for _step in range(rng.randint(1, 8)):
            for worker in pool.workers:
                if worker.running:
                    worker.streams = rng.choice((0, 0, 1, 2))
            pool.retire(draining, None)
            await asyncio.sleep(0)
            if any(w.running and not w.retiring for w in pool.workers):
                chosen, _queue = await pool.pick(CountingPlace(index=9), None, RouteRequest())
                assert not chosen.retiring and chosen.device.id not in draining
        assert all(load == 0 for load in unloads)
        for worker in pool.workers:
            worker.streams = 0
            await worker.unload("case over")
        unloads.clear()
