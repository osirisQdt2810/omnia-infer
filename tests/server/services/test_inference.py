"""``InferenceService.call()``: a hand-config model is ready the moment it is registered (it
has no library entry to wait on); a ``selection`` job merely queued or running never makes an
ALREADY-SERVED model not-ready, for its own kind or any other — only the brief
``ApplySelectionStep`` swap itself (the old pool stopped, the new one registered) does, and only
for as long as that swap actually runs."""

from __future__ import annotations

from pathlib import Path

import pytest

from omnia_infer.core.errors import NotConfigured
from omnia_infer.core.home import HomeLayout
from omnia_infer.inference.install.state.models import LibraryEntry
from omnia_infer.inference.serving import ConfigSwap, ModelManager
from omnia_infer.inference.serving.replicas.pool import WorkerPool
from omnia_infer.server.services.failures import ModelNotReady
from omnia_infer.server.services.inference import InferenceService, ModelResolver, UpstreamCall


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


def _service(model_manager, model_library, job_board, config_swap=None):
    return InferenceService(model_manager, ModelResolver(model_manager), model_library,
                            job_board, config_swap or ConfigSwap(), HomeLayout(Path("home")))


async def test_a_hand_config_model_answers_with_no_library_entry_at_all():
    service = _service(_manager(), FakeModelLibrary(), FakeJobBoard([]))

    response, worker = await service.call("text", UpstreamCall("POST", "/v1/chat", b"{}"))

    assert response == "ok"


async def test_a_catalog_tracked_model_with_no_weights_yet_is_not_ready():
    from omnia_infer.inference.install.state.models import ModelLibrary

    library = ModelLibrary(None)
    library.entry = lambda model_id: LibraryEntry()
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


async def test_a_selection_job_for_the_same_kind_does_not_block_an_already_served_model():
    """The review's own named bug: picking B for a kind must not 503 A for the whole of B's
    download — A keeps answering until the apply step actually swaps it out."""
    jobs = FakeJobBoard([_Job("selection", "running", affected_kinds=frozenset({"text"}))])
    service = _service(_manager(kind="text"), FakeModelLibrary(), jobs)

    response, _worker = await service.call("text", UpstreamCall("POST", "/v1/chat", b"{}"))

    assert response == "ok"


async def test_a_selection_job_with_no_affected_kinds_recorded_does_not_block_it_either():
    """``affected_kinds=None`` (a job that never set it) still never
    blocks a model that is ALREADY served — only ``model_id is None`` (below) reads it at
    all."""
    jobs = FakeJobBoard([_Job("selection", "running")])
    service = _service(_manager(kind="text"), FakeModelLibrary(), jobs)

    response, _worker = await service.call("text", UpstreamCall("POST", "/v1/chat", b"{}"))

    assert response == "ok"


async def test_a_selection_job_blocks_a_kind_with_no_model_registered_yet():
    """The conservative "every kind" default still applies to the one case it is for: nothing
    of this kind is registered yet, and a job with no ``affected_kinds`` of its own might be
    about to set one up."""
    manager = ModelManager({})
    jobs = FakeJobBoard([_Job("selection", "running")])
    service = _service(manager, FakeModelLibrary(), jobs)

    with pytest.raises(ModelNotReady):
        await service.call("text", UpstreamCall("POST", "/v1/chat", b"{}"))


async def test_the_apply_step_itself_blocks_an_already_served_model():
    """The one window a served model DOES answer ``model_not_ready``: the real
    ``ConfigSwap.swap()`` while its own ``apply`` runs (old pool stopped, new one not
    registered yet) — proven through the real primitive, not a flag poked by hand."""
    config_swap = ConfigSwap()
    service = _service(_manager(kind="text"), FakeModelLibrary(), FakeJobBoard([]), config_swap)
    raised = []

    async def apply():
        try:
            await service.call("text", UpstreamCall("POST", "/v1/chat", b"{}"))
        except ModelNotReady:
            raised.append(True)

    await config_swap.swap(apply)

    assert raised == [True]


async def test_no_model_of_this_kind_and_no_job_touching_it_is_not_configured():
    manager = ModelManager({})
    jobs = FakeJobBoard([_Job("selection", "running", affected_kinds=frozenset({"stt"}))])
    service = _service(manager, FakeModelLibrary(), jobs)

    with pytest.raises(NotConfigured):
        await service.call("text", UpstreamCall("POST", "/v1/chat", b"{}"))


async def test_a_vllm_model_without_room_on_its_device_is_gpu_unavailable(tmp_path):
    """The whole path with a fake probe: placement picks the device (it has the model's own
    need free), vLLM's launch refuses it (not with the headroom on top), and the client gets
    ``gpu_unavailable`` (``insufficient_memory``) — no process is ever started."""
    from omnia_infer.inference.engines.launch import EngineEnv, ServedModel
    from omnia_infer.inference.engines.text.vllm import VllmEngine
    from omnia_infer.server.services.failures import GpuUnavailable
    from tests.helpers import fake_probe, gpu

    probe = fake_probe([gpu(0, used=24564 - 15500, total=24564)])
    manager = ModelManager({"nvidia": probe}, exclusive=True)
    model = ServedModel(id="qwen", kind="text", mode="gpu", required_mib=15000,
                        options={"model": "/weights/qwen"})
    started = []

    def launch_factory(port, device):
        launch = VllmEngine().launch(model, device, EngineEnv(tmp_path / "env", tmp_path), port)
        started.append(launch)
        return launch

    pool = WorkerPool("qwen", 15000, tmp_path / "logs", launch_factory=launch_factory)
    manager.register("qwen", "text", pool, "nvidia", True, "vllm")
    service = _service(manager, FakeModelLibrary(), FakeJobBoard([]))

    with pytest.raises(GpuUnavailable) as raised:
        await service.call("text", UpstreamCall("POST", "/v1/chat/completions", b"{}"))

    assert raised.value.extra["reason_code"] == "insufficient_memory"
    assert raised.value.status == 503 and raised.value.retry_after
    assert started == []


async def test_a_model_whose_device_is_taken_is_engine_busy_not_a_500(tmp_path):
    """Placement finds no device with the room (another user's card, busy): the client gets
    ``engine_busy`` (503, Retry-After), never an uncaught ``EngineBusy``."""
    from omnia_infer.server.services.failures import EngineBusyFailure
    from tests.helpers import fake_probe, gpu

    manager = ModelManager({"nvidia": fake_probe([gpu(0, used=20000, busy=True)])})
    pool = WorkerPool("qwen", 15000, tmp_path / "logs", launch_factory=lambda port, device: None)
    manager.register("qwen", "text", pool, "nvidia", True, "vllm")
    service = _service(manager, FakeModelLibrary(), FakeJobBoard([]))

    with pytest.raises(EngineBusyFailure) as raised:
        await service.call("text", UpstreamCall("POST", "/v1/chat/completions", b"{}"))

    assert raised.value.code == "engine_busy" and raised.value.status == 503
    assert raised.value.retry_after > 0


def _foreign_probe():
    """An NVIDIA probe whose every card holds a compute process of another user's."""
    from omnia_infer.devices import ProcessOwners
    from omnia_infer.devices.probes.nvidia import NvidiaProbe

    class NobodyIsUs(ProcessOwners):
        def ours(self, pid):
            return False

    rows = "0, A5000, 24564, 900, 0, GPU-a\n1, A5000, 24564, 900, 0, GPU-b\n"
    apps = "100, GPU-a, 800\n200, GPU-b, 800\n"

    class SharedProbe(NvidiaProbe):
        def list_devices(self):
            return self.parse(rows, apps, NobodyIsUs())

    return SharedProbe()


async def test_every_gpu_in_use_by_another_user_is_gpu_unavailable(tmp_path):
    """``[devices] exclusive``: no fallback to a shared card, and nothing is started."""
    from omnia_infer.server.services.failures import GpuUnavailable

    manager = ModelManager({"nvidia": _foreign_probe()}, exclusive=True)
    started = []
    pool = WorkerPool("qwen", 15000, tmp_path / "logs",
                      launch_factory=lambda port, device: started.append(device))
    manager.register("qwen", "text", pool, "nvidia", True, "vllm")
    service = _service(manager, FakeModelLibrary(), FakeJobBoard([]))

    with pytest.raises(GpuUnavailable, match="every GPU is in use by another user") as raised:
        await service.call("text", UpstreamCall("POST", "/v1/chat/completions", b"{}"))

    assert raised.value.code == "gpu_unavailable" and raised.value.status == 503
    assert raised.value.extra["reason_code"] == "in_use_by_another_user"
    assert started == []


async def test_turned_off_a_shared_card_is_used_as_before(tmp_path):
    class Placed(Exception):
        """Raised by the launch, once the device is chosen: nothing is really started."""

    manager = ModelManager({"nvidia": _foreign_probe()}, exclusive=True, user_exclusive=False)
    placed = []

    def launch_factory(port, device):
        placed.append(device)
        raise Placed

    pool = WorkerPool("qwen", 15000, tmp_path / "logs", launch_factory=launch_factory)
    manager.register("qwen", "text", pool, "nvidia", True, "vllm")

    with pytest.raises(Placed):
        await manager.forward("qwen", "POST", "/v1/chat/completions", b"{}", {})

    assert [d.id for d in placed] == ["nvidia:1"]


async def test_a_running_model_keeps_answering_when_another_user_joins_its_card(tmp_path):
    """Exclusive placement decides where a model STARTS: one already running is left alone,
    and never refused per request."""
    from omnia_infer.inference.serving.replicas.request_queue import RequestQueue

    class RunningWorker:
        running = True

        async def send(self, method, path, body, headers):
            return "answered"

    manager = ModelManager({"nvidia": _foreign_probe()}, exclusive=True)
    pool = WorkerPool("qwen", 15000, tmp_path / "logs", launch_factory=lambda port, device: None)
    pool._workers.append(RunningWorker())
    pool._queues.append(RequestQueue(max_concurrency=1))
    manager.register("qwen", "text", pool, "nvidia", True, "vllm")

    response, _worker = await manager.forward("qwen", "POST", "/v1/chat/completions", b"{}", {})

    assert response == "answered"
