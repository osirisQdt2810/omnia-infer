"""``ModelManager`` and its route table: ``register`` points the pool at it and tells the
watchers; ``unregister`` tells them too; and a pool unregistered while a request waits at its
door still serves it from its own row."""

from __future__ import annotations

import asyncio

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.coordinator.replicas.pool import ReplicaPool
from omnia_infer.core.home.tables import RoutingSettings
from tests.coordinator.replicas.test_pool import CountingPlace
from tests.fakes.asking import to_pool
from tests.fakes.managers import local_manager
from tests.helpers import FakeRuns, until

REF = ModelRef("m", Mode.GPU)


def _pool(tmp_path) -> ReplicaPool:
    return ReplicaPool("m", 1000, launch_factory=lambda port, device, offload: None,
                      max_replicas=2, routing=RoutingSettings())


async def test_register_and_unregister_tell_the_watchers(tmp_path):
    manager = local_manager({})
    pool = _pool(tmp_path)
    known = manager.routes.current()
    waiting = asyncio.ensure_future(manager.routes.watch(known.epoch, known.version, 30.0))
    await asyncio.sleep(0.01)
    manager.register(REF, "text", pool, "nvidia", "vllm")
    assert pool.ref == REF and pool.route_source is manager.routes
    snapshot = await asyncio.wait_for(waiting, 1.0)
    assert [(r.model, r.mode, r.kind, r.engine) for r in snapshot.models] == [
        ("m", "gpu", "text", "vllm")]
    waiting = asyncio.ensure_future(manager.routes.watch(snapshot.epoch, snapshot.version, 30.0))
    await asyncio.sleep(0.01)
    manager.unregister(REF)
    assert (await asyncio.wait_for(waiting, 1.0)).models == ()
    manager.register(REF, "text", pool, "nvidia", "vllm")
    manager.unregister_all("m")
    assert manager.routes.current().models == ()


async def test_unregistered_mid_wait_it_still_serves_from_its_own_row(tmp_path, monkeypatch):
    FakeRuns(monkeypatch)
    manager = local_manager({})
    pool = _pool(tmp_path)
    manager.register(REF, "text", pool, "nvidia", "vllm")
    for index in range(2):
        replica, _queue = pool._new_replica()
        replica.begin(CountingPlace(index=index), pool.load_wait_seconds)
        await replica.started()
    pool.drain()
    held = asyncio.ensure_future(to_pool(pool, CountingPlace(), "POST", "/x", b"{}", {}))
    await until(lambda: pool.waiting() == 1)
    manager.unregister(REF)
    assert manager.routes.routes(REF) is None
    pool.undrain()
    response, _replica = await asyncio.wait_for(held, 1.0)
    assert response.startswith("m on nvidia:")
