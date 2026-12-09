"""``Worker.generation``: counted up at each launch, so each run of a replica is told apart (the
router's affinity is keyed by it)."""

from __future__ import annotations

from omnia_infer.inference.serving.replicas.worker import Worker
from tests.helpers import FakeWorkers, free_port, gpu


async def test_it_counts_each_launch(tmp_path, monkeypatch):
    FakeWorkers(monkeypatch)
    worker = Worker("m", lambda port, device, offload: None, free_port(), tmp_path)
    assert worker.generation == 0
    await worker.load(gpu(0))
    assert worker.generation == 1
    await worker.load(gpu(0))
    assert worker.generation == 1, "already running: no launch"
    await worker.unload("test")
    await worker.load(gpu(0))
    assert worker.generation == 2
