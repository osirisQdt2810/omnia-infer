"""``ReplicaPool.retire``'s properties over seeded random loads (200 cases): no request is ever
chosen onto a retiring replica, and a retiring replica is unloaded only at load 0."""

from __future__ import annotations

import asyncio
import random

from omnia_infer.coordinator.replicas.pool import ReplicaPool
from omnia_infer.coordinator.replicas.replica import Replica
from omnia_infer.core.home.tables import RoutingSettings
from omnia_infer.router import RouteRequest
from tests.coordinator.replicas.test_pool import CountingPlace
from tests.helpers import FakeRuns

CASES = 200


async def test_never_routed_to_a_retiring_replica_and_unloaded_only_when_idle(tmp_path,
                                                                             monkeypatch):
    FakeRuns(monkeypatch)
    unloads: list[int] = []
    fake_unload = Replica.unload

    async def counted(replica, reason):
        if replica.running:
            unloads.append(replica.streams)  # its load, the moment it is unloaded
        await fake_unload(replica, reason)

    monkeypatch.setattr(Replica, "unload", counted)
    rng = random.Random(5)
    for _case in range(CASES):
        count = rng.randint(2, 4)
        pool = ReplicaPool("m", 1000, launch_factory=lambda *_: None,
                          max_replicas=count, max_concurrency=8, routing=RoutingSettings())
        for index in range(count):
            replica, _queue = pool._new_replica()
            replica.begin(CountingPlace(index=index), pool.load_wait_seconds)
            await replica.started()
        draining = frozenset(f"nvidia:{i}" for i in range(count) if rng.random() < 0.5)
        for _step in range(rng.randint(1, 8)):
            for replica in pool.replicas:
                if replica.running:
                    replica.streams = rng.choice((0, 0, 1, 2))
            pool.retire(draining, None)
            await asyncio.sleep(0)
            if any(w.running and not w.retiring for w in pool.replicas):
                chosen, _queue = await pool.pick(CountingPlace(index=9), None, RouteRequest())
                assert not chosen.retiring and chosen.device.id not in draining
        assert all(load == 0 for load in unloads)
        for replica in pool.replicas:
            replica.streams = 0
            await replica.unload("case over")
        unloads.clear()
