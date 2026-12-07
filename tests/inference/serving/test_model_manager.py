"""``ModelManager.engines_in_use()``: the engines a live pool uses right now, regardless of
which service registered it."""

from __future__ import annotations

from omnia_infer.inference.serving import ModelManager
from omnia_infer.inference.serving.replicas.pool import WorkerPool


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


def test_listing_reports_a_gpu_registration_as_gpu_mode_and_on_gpu():
    """The review's own bug: ``/v1/models`` answered ``"mode": ""`` and ``"on_gpu": false`` for
    a model restored or picked in GPU mode — ``listing()`` dropped both from the dict, so
    ``ModelObject``'s own defaults (``mode=""``, ``on_gpu=False``) always won."""
    manager = ModelManager({})
    manager.register("gemma", "text", _pool("gemma"), "nvidia", True, "vllm")

    entry = next(e for e in manager.listing() if e["id"] == "gemma")

    assert entry["mode"] == "gpu"
    assert entry["on_gpu"] is True


def test_listing_reports_a_cpu_registration_as_cpu_mode_and_not_on_gpu():
    manager = ModelManager({})
    manager.register("a", "text", _pool("a"), "cpu", False, "llamacpp")

    entry = next(e for e in manager.listing() if e["id"] == "a")

    assert entry["mode"] == "cpu"
    assert entry["on_gpu"] is False
