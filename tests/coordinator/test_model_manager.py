"""``ModelManager``: models registered by ``ModelRef`` — one model may be registered in both
modes, each its own pool; what runs, where, and which engines are in use."""

from __future__ import annotations

import asyncio

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.coordinator.metrics import ServingMetrics
from omnia_infer.coordinator.model_manager import ModelManager, Occupancy
from omnia_infer.coordinator.replicas.pool import WorkerPool
from omnia_infer.core.telemetry import MetricRegistry
from tests.fakes.managers import local_manager
from tests.helpers import FakeWorkers, fake_probe, gpu, until

CPU = ModelRef("qwen", Mode.CPU)
GPU = ModelRef("qwen", Mode.GPU)


def _pool(model_id: str, required_mib: int = 0, logs=None) -> WorkerPool:
    return WorkerPool(model_id, required_mib, logs,
                      launch_factory=lambda port, device, offload: None)


def _manager() -> ModelManager:
    return local_manager({"cpu": fake_probe([gpu(0, backend="cpu")], backend="cpu"),
                         "nvidia": fake_probe([gpu(0)])})


def test_engines_in_use_lists_every_registered_pool_own_engine():
    manager = local_manager({})
    manager.register(ModelRef("a", Mode.CPU), "text", _pool("a"), "cpu", "llamacpp")
    manager.register(ModelRef("b", Mode.CPU), "stt", _pool("b"), "cpu", "faster_whisper")
    assert manager.engines_in_use() == frozenset({"llamacpp", "faster_whisper"})


def test_one_model_registers_in_both_modes_each_its_own_pool():
    manager = _manager()
    manager.register(CPU, "text", _pool("qwen"), "cpu", "llamacpp")
    manager.register(GPU, "text", _pool("qwen"), "nvidia", "llamacpp")
    assert manager.registered(CPU) and manager.registered(GPU)
    assert not manager.registered(ModelRef("other", Mode.CPU))


def test_unregister_all_takes_every_mode_of_a_model_only():
    manager = _manager()
    manager.register(CPU, "text", _pool("qwen"), "cpu", "llamacpp")
    manager.register(GPU, "text", _pool("qwen"), "nvidia", "llamacpp")
    manager.register(ModelRef("b", Mode.CPU), "stt", _pool("b"), "cpu", "faster_whisper")
    assert len(manager.unregister_all("qwen")) == 2
    assert not manager.registered(CPU) and not manager.registered(GPU)
    assert manager.engines_in_use() == frozenset({"faster_whisper"})


async def test_loaded_modes_and_seat_follow_what_runs(monkeypatch, tmp_path):
    FakeWorkers(monkeypatch)
    manager = _manager()
    manager.register(CPU, "text", _pool("qwen", logs=tmp_path), "cpu", "llamacpp")
    manager.register(GPU, "text", _pool("qwen", 2000, tmp_path), "nvidia", "llamacpp")
    assert manager.loaded_modes("qwen") == ()
    assert manager.seat_of(GPU) == ("", 0.0)

    response, _worker = await manager.forward(GPU, "POST", "/v1/chat/completions", b"{}", {})

    assert response == "qwen on nvidia:0"
    assert manager.loaded_modes("qwen") == ("gpu",)
    assert manager.seat_of(GPU) == ("nvidia:0", 0.0)
    rows = {row["mode"]: row for row in manager.status()}
    assert rows["gpu"]["running"] and rows["gpu"]["device"] == "nvidia:0"
    assert not rows["cpu"]["running"] and rows["cpu"]["device"] is None


async def test_stop_all_on_one_device_kind_leaves_the_other(monkeypatch, tmp_path):
    FakeWorkers(monkeypatch)
    manager = _manager()
    manager.register(CPU, "text", _pool("qwen", logs=tmp_path), "cpu", "llamacpp")
    manager.register(GPU, "text", _pool("qwen", 2000, tmp_path), "nvidia", "llamacpp")
    for ref in (CPU, GPU):
        await manager.forward(ref, "POST", "/x", b"{}", {})

    assert await manager.stop_all("asked to stop", device="gpu") == ["qwen"]
    assert manager.loaded_modes("qwen") == ("cpu",)


async def test_occupancy_counts_each_pools_load(monkeypatch, tmp_path):
    fakes = FakeWorkers(monkeypatch)
    fakes.hold(fakes.reply, "qwen")
    manager = _manager()
    manager.register(CPU, "text", _pool("qwen", logs=tmp_path), "cpu", "llamacpp")
    manager.register(GPU, "text", _pool("qwen", 2000, tmp_path), "nvidia", "llamacpp")
    assert manager.occupancy() == [Occupancy(CPU, 0, 0, 0, 0), Occupancy(GPU, 0, 0, 0, 0)]

    sending = asyncio.create_task(manager.forward(GPU, "POST", "/x", b"{}", {}))
    await until(lambda: manager.occupancy()[1].in_flight == 1)

    assert manager.occupancy()[1] == Occupancy(GPU, 1, 0, 1, 0)
    fakes.reply["qwen"].set()
    await sending
    assert manager.occupancy()[1] == Occupancy(GPU, 0, 0, 1, 0)


async def test_its_placements_and_pools_record_into_its_metrics(monkeypatch, tmp_path):
    FakeWorkers(monkeypatch)
    registry = MetricRegistry()
    metrics = ServingMetrics(registry)
    manager = local_manager({"nvidia": fake_probe([gpu(0)])}, metrics=metrics)
    pool = _pool("qwen", 2000, tmp_path)
    manager.register(GPU, "text", pool, "nvidia", "llamacpp")
    assert (pool.meter.model, pool.meter.mode) == ("qwen", "gpu")

    await manager.forward(GPU, "POST", "/x", b"{}", {})

    assert metrics.placements.samples() == [({"probe": "nvidia", "step": "new_gpu"}, 1.0)]
    assert metrics.loads.samples() == [({"model": "qwen", "mode": "gpu", "outcome": "ok"}, 1.0)]
    text = registry.render()
    assert 'omnia_infer_queue_wait_seconds_count{model="qwen",mode="gpu",stage="slot"} 1.0' in text
    assert 'omnia_infer_replicas{model="qwen",mode="gpu",state="running"} 1.0' in text


async def test_spare_is_handed_only_to_a_gpu_pool_allowed_more_than_one_replica(monkeypatch,
                                                                                tmp_path):
    handed = {}

    async def forward(pool, place, method, path, body, headers, *, spare=None, flow=None):
        handed[pool.model_id] = spare
        return "ok", None

    monkeypatch.setattr(WorkerPool, "forward", forward)
    manager = _manager()
    pools = {"cpu2": (WorkerPool("cpu2", 0, tmp_path, launch_factory=lambda *a: None,
                                 max_replicas=2), CPU, "cpu"),
             "gpu1": (WorkerPool("gpu1", 0, tmp_path, launch_factory=lambda *a: None), GPU,
                      "nvidia"),
             "gpu2": (WorkerPool("gpu2", 0, tmp_path, launch_factory=lambda *a: None,
                                 max_replicas=2), GPU, "nvidia")}
    for model_id, (pool, ref, probe) in pools.items():
        manager.register(ModelRef(model_id, ref.mode), "text", pool, probe, "vllm")
        await manager.forward(ModelRef(model_id, ref.mode), "POST", "/x", b"{}", {})
    assert handed["cpu2"] is None and handed["gpu1"] is None and callable(handed["gpu2"])


async def test_status_rows_list_each_replica(monkeypatch, tmp_path):
    FakeWorkers(monkeypatch)
    manager = _manager()
    manager.register(GPU, "text", _pool("qwen", 2000, tmp_path), "nvidia", "llamacpp")
    [row] = manager.status()
    assert row["replicas"] == []
    await manager.forward(GPU, "POST", "/x", b"{}", {})
    [row] = manager.status()
    [replica] = row["replicas"]
    assert replica["device"] == "nvidia:0" and replica["running"] and replica["in_flight"] == 0
