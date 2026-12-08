"""``ModelManager``: models registered by ``ModelRef`` — one model may be registered in both
modes, each its own pool; what runs, where, and which engines are in use."""

from __future__ import annotations

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.inference.serving import ModelManager
from omnia_infer.inference.serving.replicas.pool import WorkerPool
from tests.helpers import FakeWorkers, fake_probe, gpu

CPU = ModelRef("qwen", Mode.CPU)
GPU = ModelRef("qwen", Mode.GPU)


def _pool(model_id: str, required_mib: int = 0, logs=None) -> WorkerPool:
    return WorkerPool(model_id, required_mib, logs,
                      launch_factory=lambda port, device, offload: None)


def _manager() -> ModelManager:
    return ModelManager({"cpu": fake_probe([gpu(0)], backend="cpu"),
                         "nvidia": fake_probe([gpu(0)])})


def test_engines_in_use_lists_every_registered_pool_own_engine():
    manager = ModelManager({})
    manager.register(ModelRef("a", Mode.CPU), "text", _pool("a"), "cpu", "llamacpp")
    manager.register(ModelRef("b", Mode.CPU), "stt", _pool("b"), "cpu", "faster_whisper")
    assert manager.engines_in_use() == frozenset({"llamacpp", "faster_whisper"})


def test_one_model_registers_in_both_modes_each_its_own_pool():
    manager = _manager()
    manager.register(CPU, "text", _pool("qwen"), "cpu", "llamacpp")
    manager.register(GPU, "text", _pool("qwen"), "nvidia", "llamacpp")
    assert manager.registered(CPU) and manager.registered(GPU)
    assert manager.kind_of(GPU) == "text"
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
