"""``InferenceService.call()``: a hand-config model is ready the moment it is registered (it
has no library entry to wait on); a ``selection`` job in flight only makes the kinds it
actually touches not-ready, never an unrelated one already being served."""

from __future__ import annotations

import pytest

from omnia_infer.services.failures import ModelNotReady, NotConfigured
from omnia_infer.services.inference.inference_service import InferenceService
from omnia_infer.services.inference.model_resolver import ModelResolver
from omnia_infer.services.inference.upstream_call import UpstreamCall
from omnia_infer.serving import ModelManager
from omnia_infer.serving.worker_pool import WorkerPool


class FakeJobBoard:
    def __init__(self, jobs):
        self._jobs = list(jobs)

    def list(self):
        return self._jobs


class _Job:
    def __init__(self, kind, state, affected_kinds=None):
        self.kind = kind
        self.state = state
        self.affected_kinds = affected_kinds


class FakeModelLibrary:
    """A library tracking nothing (every model is a hand config): ``.entry()`` would default
    to ``weights_present=False``, so this proves a hand model is never asked."""

    def tracks(self, model_id):
        return False

    def entry(self, model_id):
        raise AssertionError("a hand-config model must never be asked for its library entry")


def _pool(model_id):
    return WorkerPool(model_id, 0, None, launch_factory=lambda port, device: None)


def _manager(model_id="hand-model", kind="text"):
    """A real ``ModelManager`` with the one model registered; ``.forward()`` itself (device
    placement, the worker's own HTTP call) is not this test's concern, so it is stubbed to a
    sentinel once the pre-check logic in ``InferenceService.call()`` has already run."""
    manager = ModelManager({})
    manager.register(model_id, kind, _pool(model_id), "cpu", False, "vllm")

    async def forward(model_id, method, path, body, headers):
        return "ok", None

    manager.forward = forward
    return manager


def _service(model_manager, model_library, job_board):
    return InferenceService(model_manager, ModelResolver(model_manager), model_library,
                            job_board)


async def test_a_hand_config_model_answers_with_no_library_entry_at_all():
    service = _service(_manager(), FakeModelLibrary(), FakeJobBoard([]))

    response, worker = await service.call("text", UpstreamCall("POST", "/v1/chat", b"{}"))

    assert response == "ok"


async def test_a_catalog_tracked_model_with_no_weights_yet_is_not_ready():
    from omnia_infer.install.model_library import ModelLibrary

    library = ModelLibrary(None)
    library.entry = lambda model_id: type("E", (), {"weights_present": False})()
    library.tracks = lambda model_id: True
    service = _service(_manager(), library, FakeJobBoard([]))

    with pytest.raises(ModelNotReady):
        await service.call("text", UpstreamCall("POST", "/v1/chat", b"{}"))


async def test_a_selection_job_for_a_different_kind_never_blocks_this_one():
    """The regression this round's review named: an unrelated served model must keep
    answering during another pick's download."""
    jobs = FakeJobBoard([_Job("selection", "running", affected_kinds=frozenset({"stt"}))])
    service = _service(_manager(kind="text"), FakeModelLibrary(), jobs)

    response, _worker = await service.call("text", UpstreamCall("POST", "/v1/chat", b"{}"))

    assert response == "ok"


async def test_a_selection_job_for_the_same_kind_does_block_it():
    jobs = FakeJobBoard([_Job("selection", "running", affected_kinds=frozenset({"text"}))])
    service = _service(_manager(kind="text"), FakeModelLibrary(), jobs)

    with pytest.raises(ModelNotReady):
        await service.call("text", UpstreamCall("POST", "/v1/chat", b"{}"))


async def test_a_selection_job_with_no_affected_kinds_recorded_blocks_everything():
    """``affected_kinds=None`` (a ``migrate`` job, or anything that never set it) is the
    conservative "every kind" default."""
    jobs = FakeJobBoard([_Job("migrate", "running")])
    service = _service(_manager(kind="text"), FakeModelLibrary(), jobs)

    with pytest.raises(ModelNotReady):
        await service.call("text", UpstreamCall("POST", "/v1/chat", b"{}"))


async def test_no_model_of_this_kind_and_no_job_touching_it_is_not_configured():
    manager = ModelManager({})
    jobs = FakeJobBoard([_Job("selection", "running", affected_kinds=frozenset({"stt"}))])
    service = _service(manager, FakeModelLibrary(), jobs)

    with pytest.raises(NotConfigured):
        await service.call("text", UpstreamCall("POST", "/v1/chat", b"{}"))
