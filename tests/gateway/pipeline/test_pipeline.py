"""``Pipeline``: the request's model and mode (its ``X-Omnia-Mode`` header) are resolved, its pool
is ensured, and the first request loads it; each "not now" of the coordinator reaches the client as
its own error code. The steps go in their order, and each has the rest of the way."""

from __future__ import annotations

import asyncio

import pytest

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.coordinator.placement.placement import EngineBusy
from omnia_infer.coordinator.replicas.pool import ReplicaPool
from omnia_infer.core.contracts.admission.refusals import (
    DevicesInUse,
    EnsureRefused,
    LoadTimeout,
    QueueFull,
)
from omnia_infer.core.failures import (
    EngineBusyFailure,
    GpuUnavailable,
    ModelNotInstalled,
    ModelNotReady,
    QueueFullFailure,
)
from omnia_infer.core.telemetry import MetricRegistry, RequestContext
from omnia_infer.gateway.metrics import GatewayMetrics
from omnia_infer.gateway.pipeline.exchange import Forwarded, UpstreamCall
from omnia_infer.gateway.pipeline.pipeline import Pipeline
from omnia_infer.gateway.pipeline.stages.resolve import ModelsHere, Resolve
from tests.coordinator.models.test_installed import QWEN, _installed
from tests.fakes.asking import to_model, way, way_to
from tests.fakes.managers import local_manager
from tests.helpers import FakeRuns, Reply, fake_probe, gpu, until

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


def _chat(body, headers=()):
    return UpstreamCall("text", "POST", CHAT, body, dict(headers), counts_tokens=True)


def _pipeline(manager, installed):
    return way(manager, installed, GatewayMetrics(MetricRegistry(), "test"))


def _one_gpu_model(manager, pool, model_id="qwen"):
    ref = ModelRef(model_id, Mode.GPU)
    manager.register(ref, "text", pool, "nvidia", "vllm")
    return _pipeline(manager, OneModel(ref))


class TestACall:
    async def test_the_first_request_loads_the_model_in_the_policys_mode(self, tmp_path,
                                                                        monkeypatch):
        fakes = FakeRuns(monkeypatch)
        installed, manager, _factory = _installed(tmp_path)
        response = (await _pipeline(manager, installed)(_chat(QWEN_BODY))).response
        assert response == f"{QWEN} on nvidia:0"
        assert fakes.launched == [(QWEN, "nvidia:0", 0.0)]

    async def test_the_header_routes_it_to_that_mode(self, tmp_path, monkeypatch):
        FakeRuns(monkeypatch)
        installed, manager, _factory = _installed(tmp_path)
        response = (await _pipeline(manager, installed)(
            _chat(QWEN_BODY, {"x-omnia-mode": "cpu"}))).response
        assert response == f"{QWEN} on cpu:0"
        assert manager.loaded_modes(QWEN) == ("cpu",)

    async def test_a_model_not_installed_is_404_and_nothing_loads(self, tmp_path, monkeypatch):
        fakes = FakeRuns(monkeypatch)
        installed, manager, _factory = _installed(tmp_path, weights=())
        with pytest.raises(ModelNotInstalled) as refused:
            await _pipeline(manager, installed)(_chat(QWEN_BODY, {"x-omnia-mode": "gpu"}))
        assert refused.value.code == "model_not_installed" and refused.value.status == 404
        assert fakes.launched == []

    async def test_wait_times_out_with_model_not_ready(self, tmp_path, monkeypatch):
        fakes = FakeRuns(monkeypatch)
        fakes.hold(fakes.ready, QWEN)
        installed, manager, _factory = _installed(tmp_path)
        manager.load_wait_seconds = 0.05
        with pytest.raises(ModelNotReady) as refused:
            await _pipeline(manager, installed)(_chat(QWEN_BODY))
        assert refused.value.status == 503 and refused.value.retry_after > 0
        assert refused.value.extra == {"model": QWEN, "mode": "gpu", "missing": "load"}
        fakes.ready[QWEN].set()

    async def test_a_full_waiting_room_is_queue_full(self, tmp_path, monkeypatch):
        fakes = FakeRuns(monkeypatch)
        fakes.hold(fakes.ready, QWEN)
        installed, manager, _factory = _installed(tmp_path)
        pipeline = _pipeline(manager, installed)
        call = _chat(QWEN_BODY)
        waiting = asyncio.create_task(pipeline(call))
        await until(lambda: fakes.launched)
        [pool] = [p for p, _on_gpu in manager.pools()]
        for queue in pool._queues:
            queue.depth = 1
        with pytest.raises(QueueFullFailure) as refused:
            await pipeline(call)
        assert refused.value.status == 503 and refused.value.retry_after > 0
        fakes.ready[QWEN].set()
        await waiting


class TestTheGpuRefusals:
    async def test_a_vllm_model_without_room_on_its_device_is_gpu_unavailable(self, tmp_path):
        """Placement picks the device (it has the model's own need free), vLLM's launch refuses
        it (not with the headroom on top), and the client gets ``gpu_unavailable``
        (``insufficient_memory``) — no process is ever started."""
        from omnia_infer.engines.launch import EngineEnv, ServedModel
        from omnia_infer.engines.text.backends.vllm.engine import VllmEngine

        probe = fake_probe([gpu(0, used=24564 - 15500, total=24564)])
        manager = local_manager({"nvidia": probe}, exclusive=True)
        model = ServedModel(id="qwen", kind="text", mode="gpu", required_mib=15000,
                            options={"model": "/weights/qwen"})
        started = []

        def launch_factory(port, device, offload):
            launch = VllmEngine().launch(model, device, EngineEnv(tmp_path / "env", tmp_path),
                                         port)
            started.append(launch)
            return launch

        pipeline = _one_gpu_model(manager, ReplicaPool("qwen", 15000,
                                                     launch_factory=launch_factory))
        with pytest.raises(GpuUnavailable) as raised:
            await pipeline(_chat(b"{}"))
        assert raised.value.extra["reason_code"] == "insufficient_memory"
        assert raised.value.status == 503 and raised.value.retry_after
        assert started == []

    async def test_a_model_whose_device_is_taken_is_engine_busy_not_a_500(self, tmp_path):
        """No GPU has the room and nothing of this server's own could make it: ``engine_busy``
        (503, Retry-After), never an uncaught ``EngineBusy``."""
        manager = local_manager({"nvidia": fake_probe([gpu(0, used=20000, busy=True)])})
        pipeline = _one_gpu_model(manager, ReplicaPool(
            "qwen", 15000, launch_factory=lambda port, device, offload: None))
        with pytest.raises(EngineBusyFailure) as raised:
            await pipeline(_chat(b"{}"))
        assert raised.value.code == "engine_busy" and raised.value.status == 503
        assert raised.value.retry_after > 0

    async def test_every_gpu_in_use_by_another_user_is_gpu_unavailable(self, tmp_path):
        """``[devices] exclusive``: no fallback to a shared card, and nothing is started."""
        manager = local_manager({"nvidia": _foreign_probe()}, exclusive=True)
        started = []
        pipeline = _one_gpu_model(manager, ReplicaPool(
            "qwen", 15000,
            launch_factory=lambda port, device, offload: started.append(device)))
        with pytest.raises(GpuUnavailable, match="every GPU is in use by another user") as raised:
            await pipeline(_chat(b"{}"))
        assert raised.value.code == "gpu_unavailable" and raised.value.status == 503
        assert raised.value.extra["reason_code"] == "in_use_by_another_user"
        assert started == []


def _foreign_probe():
    """An NVIDIA probe whose every card holds a compute process of another user's."""
    from omnia_infer.core.devices import ProcessOwners
    from omnia_infer.core.devices.probes.nvidia.probe import NvidiaProbe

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

    manager = local_manager({"nvidia": _foreign_probe()}, exclusive=True, user_exclusive=False)
    placed = []

    def launch_factory(port, device, offload):
        placed.append(device)
        raise Placed

    ref = ModelRef("qwen", Mode.GPU)
    manager.register(ref, "text", ReplicaPool("qwen", 15000,
                                             launch_factory=launch_factory), "nvidia", "vllm")
    with pytest.raises(Placed):
        await to_model(manager, ref, "POST", CHAT, b"{}", {})
    assert [d.id for d in placed] == ["nvidia:1"]


async def test_a_running_model_keeps_answering_when_another_user_joins_its_card(monkeypatch):
    """Exclusive placement decides where a model STARTS: one already running is left alone,
    and never refused per request."""
    fakes = FakeRuns(monkeypatch)
    manager = local_manager({"nvidia": _foreign_probe()}, exclusive=True)
    pool = ReplicaPool("qwen", 15000,
                      launch_factory=lambda port, device, offload: None)
    await pool._new_replica()[0].load(fakes.host, gpu(0))
    ref = ModelRef("qwen", Mode.GPU)
    manager.register(ref, "text", pool, "nvidia", "vllm")

    response, _replica = await to_model(manager, ref, "POST", CHAT, b"{}", {})

    assert response == "qwen on nvidia:0"


class Told:
    """A last step that sends nothing: what reached it, answered or refused."""

    def __init__(self, error=None):
        self.seen, self.error = [], error

    async def __call__(self, exchange, onward=None):
        self.seen.append(exchange)
        if self.error is not None:
            raise self.error
        return Forwarded(Reply("answered"), None)


GPU_QWEN = ModelRef("qwen", Mode.GPU)


class TestTheSteps:
    async def test_each_has_the_rest_of_the_way_in_the_order_given(self):
        went = []

        class Step:
            def __init__(self, name):
                self.name = name

            async def __call__(self, exchange, onward):
                went.append(f"{self.name} >")
                forwarded = await onward(exchange)
                went.append(f"< {self.name}")
                return forwarded

        last = Told()
        pipeline = Pipeline(Resolve(ModelsHere(OneModel(GPU_QWEN))), Step("a"), Step("b"), last,
                            metrics=GatewayMetrics(MetricRegistry(), "test"))
        await pipeline(_chat(b"{}"))
        assert went == ["a >", "b >", "< b", "< a"]
        assert [exchange.ref for exchange in last.seen] == [GPU_QWEN], "resolved before any other"

    def test_the_servers_own(self):
        """Quotas only with ``[tenants]``."""
        def steps(**tenancy):
            pipeline = way(manager, OneModel(GPU_QWEN), None, **tenancy)
            return [type(stage).__name__ for stage in pipeline.stages]

        manager = local_manager({"nvidia": fake_probe([gpu(0)])})
        assert steps() == ["Resolve", "Account", "Dispatch"]
        assert steps(quota=object()) == ["Resolve", "Quota", "Account", "Dispatch"]

    async def test_the_log_line_names_the_model_from_the_first_on(self):
        context, token = RequestContext.begin("gateway-id")
        try:
            await way_to(Told(), OneModel(GPU_QWEN))(_chat(b"{}"))
        finally:
            RequestContext.end(token)
        assert (context.model, context.mode) == ("qwen", "gpu")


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
        await way_to(Told(error), OneModel(GPU_QWEN), GatewayMetrics(registry, "test"))(
            _chat(b"{}"))
    assert refused.value.code == code
    assert (f'omnia_infer_refusals_total{{model="qwen",mode="gpu",code="{code}"}} 1.0'
            in registry.render())
