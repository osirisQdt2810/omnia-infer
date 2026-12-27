"""``Worker.generation``: counted up at each launch, so each run of a replica is told apart (the
router's affinity is keyed by it)."""

from __future__ import annotations

from omnia_infer.coordinator.replicas.replica import Worker
from tests.fakes.runs import FakeHost
from tests.helpers import gpu


async def test_it_counts_each_launch():
    host = FakeHost()
    worker = Worker("m", lambda port, device, offload: None)
    assert worker.generation == 0
    await worker.load(host, gpu(0))
    assert worker.generation == 1
    await worker.load(host, gpu(0))
    assert worker.generation == 1, "already running: no launch"
    await worker.unload("test")
    await worker.load(host, gpu(0))
    assert worker.generation == 2
