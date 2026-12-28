"""``Replica.generation``: counted up at each launch, so each run of a replica is told apart (the
router's affinity is keyed by it)."""

from __future__ import annotations

from omnia_infer.coordinator.replicas.replica import Replica
from tests.fakes.runs import FakeHost
from tests.helpers import gpu


async def test_it_counts_each_launch():
    host = FakeHost()
    replica = Replica("m", lambda port, device, offload: None)
    assert replica.generation == 0
    await replica.load(host, gpu(0))
    assert replica.generation == 1
    await replica.load(host, gpu(0))
    assert replica.generation == 1, "already running: no launch"
    await replica.unload("test")
    await replica.load(host, gpu(0))
    assert replica.generation == 2
