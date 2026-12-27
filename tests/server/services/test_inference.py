"""``InferenceService.call()``: the request's model and mode (its ``X-Omnia-Mode`` header) are
resolved, its pool is ensured, and the first request loads it; each "not now" of the serving
layer reaches the client as its own error code."""

from __future__ import annotations

import asyncio

import pytest

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.core.errors import BadRequest
from omnia_infer.core.telemetry import MetricRegistry, RequestContext
from omnia_infer.devices import DevicesInUse
from omnia_infer.inference.serving.model_manager import ModelManager
from omnia_infer.inference.serving.replicas.pool import WorkerPool
from omnia_infer.inference.serving.replicas.request_queue import LoadTimeout, QueueFull
from omnia_infer.inference.serving.routing.table.source import EnsureRefused
from omnia_infer.inference.serving.scheduling.placement import EngineBusy
from omnia_infer.server.services.failures import (
    EngineBusyFailure,
    GpuUnavailable,
    ModelNotInstalled,
    ModelNotReady,
    QueueFullFailure,
)
from omnia_infer.server.services.inference import InferenceService, ModelResolver, UpstreamCall
from omnia_infer.server.services.metrics import GatewayMetrics
from tests.helpers import FakeWorkers, fake_probe, gpu, until
from tests.server.services.test_installed_models import QWEN, _installed

CHAT = "/v1/chat/completions"
QWEN_BODY = b'{"model": "qwen3-1.7b-q4_k_m"}'


class OneModel:
    """``InstalledModels`` that resolves everything to one registered ref."""

    def __init__(self, ref):
        self.ref = ref

    def resolve(self, kind, model_id, mode=None):
        return self.ref

    def ensure(self, ref):
        pass


def _service(manager, installed, metrics=None):
    metrics = metrics or GatewayMetrics(MetricRegistry(), "test")
    return InferenceService(manager, ModelResolver(installed), metrics)


def _one_gpu_model(manager, pool, model_id="qwen"):
    ref = ModelRef(model_id, Mode.GPU)
    manager.register(ref, "text", pool, "nvidia", "vllm")
    return _service(manager, OneModel(ref))


class TestTheModeHeader:
    def test_it_is_read_case_insensitively(self):
        assert ModelResolver.requested_mode({"x-omnia-mode": "GPU"}) is Mode.GPU
        assert ModelResolver.requested_mode({"X-Omnia-Mode": " cpu "}) is Mode.CPU

    def test_absent_or_empty_is_no_mode(self):
        assert ModelResolver.requested_mode({}) is None
        assert ModelResolver.requested_mode({"x-omnia-mode": ""}) is None

    def test_anything_else_is_a_bad_request(self):
        with pytest.raises(BadRequest, match="X-Omnia-Mode must be") as refused:
            ModelResolver.requested_mode({"x-omnia-mode": "tpu"})
        assert refused.value.status == 400


class TestACall:
    async def test_the_first_request_loads_the_model_in_the_policys_mode(self, tmp_path,
                                                                        monkeypatch):
        fakes = FakeWorkers(monkeypatch)
        installed, manager, _factory = _installed(tmp_path)
        response = (await _service(manager, installed).call(
            "text", UpstreamCall("POST", CHAT, QWEN_BODY))).response
        assert response == f"{QWEN} on nvidia:0"
        assert fakes.launched == [(QWEN, "nvidia:0", 0.0)]

    async def test_the_header_routes_it_to_that_mode(self, tmp_path, monkeypatch):
        FakeWorkers(monkeypatch)
        installed, manager, _factory = _installed(tmp_path)
        response = (await _service(manager, installed).call(
            "text", UpstreamCall("POST", CHAT, QWEN_BODY, {"x-omnia-mode": "cpu"}))).response
        assert response == f"{QWEN} on cpu:0"
        assert manager.loaded_modes(QWEN) == ("cpu",)

    async def test_a_model_not_installed_is_404_and_nothing_loads(self, tmp_path, monkeypatch):
        fakes = FakeWorkers(monkeypatch)
        installed, manager, _factory = _installed(tmp_path, weights=())
        with pytest.raises(ModelNotInstalled) as refused:
            await _service(manager, installed).call(
                "text", UpstreamCall("POST", CHAT, QWEN_BODY, {"x-omnia-mode": "gpu"}))
        assert refused.value.code == "model_not_installed" and refused.value.status == 404
        assert fakes.launched == []

    async def test_wait_times_out_with_model_not_ready(self, tmp_path, monkeypatch):
        fakes = FakeWorkers(monkeypatch)
        fakes.hold(fakes.ready, QWEN)
        installed, manager, _factory = _installed(tmp_path)
        manager.load_wait_seconds = 0.05
        with pytest.raises(ModelNotReady) as refused:
            await _service(manager, installed).call(
                "text", UpstreamCall("POST", CHAT, QWEN_BODY))
        assert refused.value.status == 503 and refused.value.retry_after > 0
        assert refused.value.extra == {"model": QWEN, "mode": "gpu", "missing": "load"}
        fakes.ready[QWEN].set()

    async def test_a_full_waiting_room_is_queue_full(self, tmp_path, monkeypatch):
        fakes = FakeWorkers(monkeypatch)
        fakes.hold(fakes.ready, QWEN)
        installed, manager, _factory = _installed(tmp_path)
        service = _service(manager, installed)
        call = UpstreamCall("POST", CHAT, QWEN_BODY)
        waiting = asyncio.create_task(service.call("text", call))
        await until(lambda: fakes.launched)
        [pool] = [p for p, _on_gpu in manager.pools()]
        for queue in pool._queues:
            queue.depth = 1
        with pytest.raises(QueueFullFailure) as refused:
            await service.call("text", call)
        assert refused.value.status == 503 and refused.value.retry_after > 0
        fakes.ready[QWEN].set()
        await waiting


class TestTheGpuRefusals:
    async def test_a_vllm_model_without_room_on_its_device_is_gpu_unavailable(self, tmp_path):
        """Placement picks the device (it has the model's own need free), vLLM's launch refuses
        it (not with the headroom on top), and the client gets ``gpu_unavailable``
        (``insufficient_memory``) — no process is ever started."""
        from omnia_infer.inference.engines.launch import EngineEnv, ServedModel
        from omnia_infer.inference.engines.text.vllm import VllmEngine

        probe = fake_probe([gpu(0, used=24564 - 15500, total=24564)])
        manager = ModelManager({"nvidia": probe}, exclusive=True)
        model = ServedModel(id="qwen", kind="text", mode="gpu", required_mib=15000,
                            options={"model": "/weights/qwen"})
        started = []

        def launch_factory(port, device, offload):
            launch = VllmEngine().launch(model, device, EngineEnv(tmp_path / "env", tmp_path),
                                         port)
            started.append(launch)
            return launch

        service = _one_gpu_model(manager, WorkerPool("qwen", 15000, tmp_path / "logs",
                                                     launch_factory=launch_factory))
        with pytest.raises(GpuUnavailable) as raised:
            await service.call("text", UpstreamCall("POST", CHAT, b"{}"))
        assert raised.value.extra["reason_code"] == "insufficient_memory"
        assert raised.value.status == 503 and raised.value.retry_after
        assert started == []

    async def test_a_model_whose_device_is_taken_is_engine_busy_not_a_500(self, tmp_path):
        """No GPU has the room and nothing of this server's own could make it: ``engine_busy``
        (503, Retry-After), never an uncaught ``EngineBusy``."""
        manager = ModelManager({"nvidia": fake_probe([gpu(0, used=20000, busy=True)])})
        service = _one_gpu_model(manager, WorkerPool(
            "qwen", 15000, tmp_path / "logs", launch_factory=lambda port, device, offload: None))
        with pytest.raises(EngineBusyFailure) as raised:
            await service.call("text", UpstreamCall("POST", CHAT, b"{}"))
        assert raised.value.code == "engine_busy" and raised.value.status == 503
        assert raised.value.retry_after > 0

    async def test_every_gpu_in_use_by_another_user_is_gpu_unavailable(self, tmp_path):
        """``[devices] exclusive``: no fallback to a shared card, and nothing is started."""
        manager = ModelManager({"nvidia": _foreign_probe()}, exclusive=True)
        started = []
        service = _one_gpu_model(manager, WorkerPool(
            "qwen", 15000, tmp_path / "logs",
            launch_factory=lambda port, device, offload: started.append(device)))
        with pytest.raises(GpuUnavailable, match="every GPU is in use by another user") as raised:
            await service.call("text", UpstreamCall("POST", CHAT, b"{}"))
        assert raised.value.code == "gpu_unavailable" and raised.value.status == 503
        assert raised.value.extra["reason_code"] == "in_use_by_another_user"
        assert started == []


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


async def test_turned_off_a_shared_card_is_used_as_before(tmp_path):
    class Placed(Exception):
        """Raised by the launch, once the device is chosen: nothing is really started."""

    manager = ModelManager({"nvidia": _foreign_probe()}, exclusive=True, user_exclusive=False)
    placed = []

    def launch_factory(port, device, offload):
        placed.append(device)
        raise Placed

    ref = ModelRef("qwen", Mode.GPU)
    manager.register(ref, "text", WorkerPool("qwen", 15000, tmp_path / "logs",
                                             launch_factory=launch_factory), "nvidia", "vllm")
    with pytest.raises(Placed):
        await manager.forward(ref, "POST", CHAT, b"{}", {})
    assert [d.id for d in placed] == ["nvidia:1"]


async def test_a_running_model_keeps_answering_when_another_user_joins_its_card(tmp_path):
    """Exclusive placement decides where a model STARTS: one already running is left alone,
    and never refused per request."""
    from omnia_infer.inference.serving.replicas.request_queue import RequestQueue

    class RunningWorker:
        running = True
        starting = False
        retiring = False
        streams = 0
        replica_id = "qwen#1"
        generation = 1
        device = None

        def address(self):
            return "http://127.0.0.1:1", False

        async def send(self, method, path, body, headers):
            return "answered"

    manager = ModelManager({"nvidia": _foreign_probe()}, exclusive=True)
    pool = WorkerPool("qwen", 15000, tmp_path / "logs",
                      launch_factory=lambda port, device, offload: None)
    pool._workers.append(RunningWorker())
    pool._queues.append(RequestQueue(max_concurrency=1))
    ref = ModelRef("qwen", Mode.GPU)
    manager.register(ref, "text", pool, "nvidia", "vllm")

    response, _worker = await manager.forward(ref, "POST", CHAT, b"{}", {})

    assert response == "answered"


class Recording:
    """``ModelManager.forward`` as the service calls it: the headers it was handed."""

    def __init__(self, error=None):
        self.headers = None
        self.error = error

    async def forward(self, ref, method, path, body, headers):
        self.headers = headers
        if self.error is not None:
            raise self.error
        return "answered", None


GPU_QWEN = ModelRef("qwen", Mode.GPU)


class TestTheRequestId:
    async def test_it_reaches_the_engine_in_place_of_the_clients_own(self):
        manager = Recording()
        context, token = RequestContext.begin("gateway-id")
        try:
            await _service(manager, OneModel(GPU_QWEN)).call(
                "text", UpstreamCall("POST", CHAT, b"{}", {"x-REQUEST-id": "client",
                                                           "x-extra": "kept"}))
        finally:
            RequestContext.end(token)
        assert manager.headers == {"x-extra": "kept", "X-Request-Id": "gateway-id"}
        assert (context.model, context.mode) == ("qwen", "gpu")

    async def test_a_direct_call_with_no_request_passes_the_headers_as_they_are(self):
        manager = Recording()
        await _service(manager, OneModel(GPU_QWEN)).call(
            "text", UpstreamCall("POST", CHAT, b"{}", {"x-request-id": "client"}))
        assert manager.headers == {"x-request-id": "client"}


@pytest.mark.parametrize("error, code", [
    (LoadTimeout("slow"), "model_not_ready"),
    (QueueFull("full"), "queue_full"),
    (EngineBusy("taken"), "engine_busy"),
    (EnsureRefused("no seat"), "engine_busy"),
    (DevicesInUse.everywhere(), "gpu_unavailable"),
])
async def test_each_refusal_is_counted_with_its_code(error, code):
    registry = MetricRegistry()
    with pytest.raises(Exception) as refused:
        await _service(Recording(error), OneModel(GPU_QWEN),
                       GatewayMetrics(registry, "test")).call(
            "text", UpstreamCall("POST", CHAT, b"{}"))
    assert refused.value.code == code
    assert (f'omnia_infer_refusals_total{{model="qwen",mode="gpu",code="{code}"}} 1.0'
            in registry.render())
