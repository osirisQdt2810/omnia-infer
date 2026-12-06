"""``ModelManager.engines_in_use()``: the engines a live pool uses right now, regardless of
which service registered it."""

from __future__ import annotations

from omnia_infer.serving import ModelManager
from omnia_infer.serving.worker_pool import WorkerPool


def _pool(model_id: str) -> WorkerPool:
    return WorkerPool(model_id, 0, None, launch_factory=lambda port, device: None)


def test_engines_in_use_lists_every_live_pool_own_engine():
    manager = ModelManager({})
    manager.register("a", "text", _pool("a"), "cpu", False, "llamacpp")
    manager.register("b", "stt", _pool("b"), "cpu", False, "faster_whisper")

    assert manager.engines_in_use() == frozenset({"llamacpp", "faster_whisper"})


def test_engines_in_use_drops_an_unregistered_model():
    manager = ModelManager({})
    manager.register("a", "text", _pool("a"), "cpu", False, "llamacpp")
    manager.unregister("a")

    assert manager.engines_in_use() == frozenset()
