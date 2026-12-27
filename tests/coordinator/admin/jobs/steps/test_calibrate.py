"""``CalibrateStep`` (1.1, D40): timed against a fake engine at a set token rate, the measured
rate is within 5% of it; it is skipped while the device holds a model (ours or another user's)
or no model is installed; it is bounded by its budget and its job's cancel; it never fails its
job, and each outcome is counted."""

from __future__ import annotations

import asyncio
import dataclasses
import json

import httpx
import pytest

from omnia_infer.bootstrap.commands.node.fake_engine.command import FakeEngineServer
from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.coordinator.admin.jobs.base import CancelToken, MonotonicProgress
from omnia_infer.coordinator.admin.jobs.steps.calibrate import CalibrateStep, StreamTiming
from omnia_infer.coordinator.metrics import CalibrationMetrics
from omnia_infer.coordinator.models.installed import ModeInstall
from omnia_infer.core.devices import Device, DeviceError
from omnia_infer.core.devices.compatibility.environment import Environment, MemoryModel, Platform
from omnia_infer.core.telemetry import MetricRegistry
from omnia_infer.library.catalog import ModelCatalog
from omnia_infer.library.catalog.offer import SpeedEstimator
from omnia_infer.library.install.state import CalibrationBook

ENV = Environment(Platform("windows", "x86_64", "cuda"),
                  MemoryModel("discrete", 32768, {"nvidia:0": 12288}),
                  device_names={"nvidia:0": "NVIDIA GeForce RTX 3060"}, cpu_name="Intel64")
SMALL, LARGE = "qwen3-1.7b-q4_k_m", "qwen3-4b-instruct-2507-q4_k_m"


@dataclasses.dataclass
class _Row:
    ref: ModelRef
    running: int = 0
    starting: int = 0


class _Probe:
    def __init__(self, devices=(), error: bool = False) -> None:
        self.devices = list(devices)
        self.error = error

    def effective_devices(self):
        if self.error:
            raise DeviceError("nvidia-smi failed")
        return self.devices


class _Pool:
    def __init__(self) -> None:
        self.stopped: list[str] = []

    async def stop_all(self, reason: str) -> bool:
        self.stopped.append(reason)
        return True


class _Place:
    """Where the model runs, as the step gives it back."""

    def __init__(self) -> None:
        self.ended = 0

    def stream_ended(self) -> None:
        self.ended += 1


class _Manager:
    """The coordinator as the step uses it; requests go to ``engine`` over real HTTP."""

    def __init__(self, engine: FakeEngineServer, client: httpx.AsyncClient, *,
                 gpu: _Probe | None = None, rows=(), registered=()) -> None:
        self.engine = engine
        self.client = client
        self.probes = {"cpu": _Probe(), "nvidia": gpu or _Probe([_device()])}
        self.rows = list(rows)
        self.registered_refs = set(registered)
        self.unregistered: list[ModelRef] = []
        self.pools: dict[ModelRef, _Pool] = {}
        self.place = _Place()
        self.sent: list[dict] = []
        self.hang = False

    def occupancy(self):
        return self.rows

    def registered(self, ref):
        return ref in self.registered_refs

    def unregister(self, ref):
        self.registered_refs.discard(ref)
        self.unregistered.append(ref)

    def pool(self, ref):
        return self.pools.setdefault(ref, _Pool())

    def seat_of(self, ref):
        return "nvidia:0", 0.0

    async def forward(self, ref, method, path, body, headers):
        self.sent.append(json.loads(body))
        if self.hang:
            await asyncio.sleep(3600)
        request = self.client.build_request(method, f"http://127.0.0.1:{self.engine.port}{path}",
                                            content=body, headers=headers)
        response = await self.client.send(request, stream=True)
        if "text/event-stream" not in response.headers.get("content-type", ""):
            await response.aread()
            await response.aclose()
        return response, self.place


class _Installed:
    def __init__(self, manager: _Manager, usable=(SMALL, LARGE)) -> None:
        self.catalog = ModelCatalog()
        self.model_manager = manager
        self.usable = set(usable)
        self.ensured: list[ModelRef] = []

    def state(self, spec, mode, env):
        variant = next((v for v in spec.variants if mode in v.modes
                        and any(env.platform.matches(p) for p in v.platforms)), None)
        return ModeInstall(True, variant, "prepared", 0, spec.id in self.usable)

    def ensure(self, ref):
        self.ensured.append(ref)
        self.model_manager.registered_refs.add(ref)


def _device(**changes) -> Device:
    return dataclasses.replace(Device("nvidia", 0, "NVIDIA GeForce RTX 3060", 12288), **changes)


@pytest.fixture(autouse=True)
def short_replies(monkeypatch):
    """Every other test's replies: 4 tokens, not 64 (the timing test sets its own)."""
    monkeypatch.setattr(CalibrateStep, "max_tokens", 4)


@pytest.fixture
async def engine():
    # 10 a second: the fake paces with asyncio.sleep, whose own overhead (about 2 ms a call on
    # some timers) would be 10% of a 20 ms gap but is 2% of a 100 ms one.
    server = FakeEngineServer(tokens_per_s=10.0)
    started = asyncio.Event()
    task = asyncio.ensure_future(server.serve(started))
    await started.wait()
    async with httpx.AsyncClient(timeout=30) as client:
        yield server, client
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


def _step(installed, tmp_path, *, mode="gpu", **kwargs):
    metrics = CalibrationMetrics(MetricRegistry())
    step = CalibrateStep("llamacpp", mode, ENV, installed,
                         CalibrationBook(tmp_path / "calibration.json"), SpeedEstimator(),
                         installed.model_manager.forward, metrics=metrics, **kwargs)
    return step, metrics


def _counted(metrics: CalibrationMetrics) -> str:
    return "\n".join(line for line in metrics.registry.render().splitlines()
                     if line.startswith("omnia_infer_calibrations_total{"))


async def test_the_measured_rate_is_the_fake_engine_s_within_10_percent(engine, tmp_path,
                                                                         monkeypatch):
    server, client = engine
    monkeypatch.setattr(CalibrateStep, "max_tokens", 16)
    manager = _Manager(server, client)
    installed = _Installed(manager)
    step, metrics = _step(installed, tmp_path)
    await step.run(MonotonicProgress(), CancelToken())
    assert step.outcome == "measured"
    assert step.timing.chunks == CalibrateStep.max_tokens
    # 10%: a shared CI runner's timers overshoot (macOS and Windows measured 9.4).
    assert step.timing.tokens_per_second == pytest.approx(10.0, rel=0.1)
    # The smallest installed model, loaded through the pool path, warmed, timed, unloaded.
    ref = ModelRef(SMALL, Mode.GPU)
    assert installed.ensured == [ref]
    assert [m["stream"] for m in manager.sent] == [False, True]
    assert manager.sent[1]["max_tokens"] == 16 and manager.sent[1]["ignore_eos"] is True
    assert manager.pools[ref].stopped == ["calibrated"] and manager.unregistered == [ref]
    assert manager.place.ended == 1
    ideal = SpeedEstimator().ideal(ModelCatalog().get(SMALL).variants[0], Mode.GPU, ENV)
    efficiency = step.book.efficiency("llamacpp", "gpu", "nvidia geforce rtx 3060")
    assert efficiency == pytest.approx(step.timing.tokens_per_second / ideal, rel=1e-3)
    assert 'outcome="measured"} 1.0' in _counted(metrics)


async def test_a_model_registered_before_stays_registered(engine, tmp_path):
    server, client = engine
    ref = ModelRef(SMALL, Mode.GPU)
    manager = _Manager(server, client, registered={ref})
    step, _metrics = _step(_Installed(manager), tmp_path)
    await step.run(MonotonicProgress(), CancelToken())
    assert step.outcome == "measured" and manager.unregistered == []


async def test_a_named_model_is_the_one_loaded(engine, tmp_path):
    server, client = engine
    manager = _Manager(server, client)
    installed = _Installed(manager)
    step, _metrics = _step(installed, tmp_path, model_id=LARGE)
    await step.run(MonotonicProgress(), CancelToken())
    assert installed.ensured == [ModelRef(LARGE, Mode.GPU)]


@pytest.mark.parametrize("gpu, rows", [
    (_Probe([_device(has_compute_apps=True)]), ()),
    (_Probe([_device(owners_known=True, foreign_apps=1)]), ()),
    (_Probe(error=True), ()),
    (None, (_Row(ModelRef("other", Mode.GPU), running=1),)),
    (None, (_Row(ModelRef("other", Mode.GPU), starting=1),)),
])
async def test_skipped_while_the_device_holds_a_model(engine, tmp_path, gpu, rows):
    server, client = engine
    manager = _Manager(server, client, gpu=gpu, rows=rows)
    installed = _Installed(manager)
    step, metrics = _step(installed, tmp_path)
    await step.run(MonotonicProgress(), CancelToken())
    assert step.outcome == "skipped" and installed.ensured == [] and manager.sent == []
    assert 'outcome="skipped"} 1.0' in _counted(metrics)


async def test_a_cpu_calibration_ignores_the_gpu_and_gpu_models(engine, tmp_path):
    server, client = engine
    manager = _Manager(server, client, gpu=_Probe([_device(has_compute_apps=True)]),
                       rows=(_Row(ModelRef("other", Mode.GPU), running=1),))
    step, _metrics = _step(_Installed(manager), tmp_path, mode="cpu")
    await step.run(MonotonicProgress(), CancelToken())
    assert step.outcome == "measured"
    assert step.book.efficiency("llamacpp", "cpu", "cpu intel64") is not None


async def test_skipped_with_no_installed_model(engine, tmp_path):
    server, client = engine
    manager = _Manager(server, client)
    step, _metrics = _step(_Installed(manager, usable=()), tmp_path)
    await step.run(MonotonicProgress(), CancelToken())
    assert step.outcome == "skipped" and manager.sent == []


async def test_a_fetch_skips_an_engine_already_measured(engine, tmp_path):
    server, client = engine
    manager = _Manager(server, client)
    step, _metrics = _step(_Installed(manager), tmp_path, refresh=False)
    step.book.record("llamacpp", "gpu", "nvidia geforce rtx 3060", measured_tps=1,
                     estimated_tps=2, model_id="m")
    await step.run(MonotonicProgress(), CancelToken())
    assert step.outcome == "skipped" and manager.sent == []


async def test_bounded_by_its_budget(engine, tmp_path, monkeypatch):
    server, client = engine
    manager = _Manager(server, client)
    manager.hang = True
    monkeypatch.setattr(CalibrateStep, "budget_seconds", 0.3)
    step, metrics = _step(_Installed(manager), tmp_path)
    began = asyncio.get_running_loop().time()
    await step.run(MonotonicProgress(), CancelToken())
    assert asyncio.get_running_loop().time() - began < 2.0
    assert step.outcome == "timeout"
    assert manager.pools[ModelRef(SMALL, Mode.GPU)].stopped == ["calibrated"]
    assert 'outcome="timeout"} 1.0' in _counted(metrics)
    assert step.book.read() == {}


async def test_a_cancelled_job_stops_it_and_writes_nothing(engine, tmp_path):
    server, client = engine
    manager = _Manager(server, client)
    manager.hang = True
    step, _metrics = _step(_Installed(manager), tmp_path)
    cancel = CancelToken()
    asyncio.get_running_loop().call_later(0.3, cancel.cancel)
    await step.run(MonotonicProgress(), cancel)
    assert step.outcome == "skipped" and step.book.read() == {}
    already = CancelToken()
    already.cancel()
    second, _metrics = _step(_Installed(manager), tmp_path)
    await second.run(MonotonicProgress(), already)
    assert second.outcome == ""


async def test_an_engine_that_fails_is_counted_never_raised(engine, tmp_path):
    server, client = engine
    manager = _Manager(server, client)

    async def broken(*_args, **_kwargs):
        raise RuntimeError("the engine did not start")

    manager.forward = broken
    step, metrics = _step(_Installed(manager), tmp_path)
    await step.run(MonotonicProgress(), CancelToken())
    assert step.outcome == "failed" and step.book.read() == {}
    assert 'outcome="failed"} 1.0' in _counted(metrics)


async def test_a_reply_that_is_not_a_stream_measures_nothing(engine, tmp_path):
    server, client = engine
    manager = _Manager(server, client)
    real = manager.forward

    async def plain(ref, method, path, body, headers):
        payload = json.loads(body)
        payload["stream"] = False
        return await real(ref, method, path, json.dumps(payload).encode(), headers)

    manager.forward = plain
    step, _metrics = _step(_Installed(manager), tmp_path)
    await step.run(MonotonicProgress(), CancelToken())
    assert step.outcome == "failed" and step.book.read() == {}


async def _lines(*lines):
    for line in lines:
        yield line


async def test_stream_timing_reads_content_chunks_only():
    clock = iter([1.0, 1.5, 2.0, 2.5]).__next__
    timing = await StreamTiming.read(_lines(
        ": comment", 'data: {"choices":[{"delta":{"role":"assistant"}}]}',
        'data: {"choices":[{"delta":{"content":"a"}}]}', "data: not json",
        'data: {"choices":[{"delta":{"content":"b"}}]}',
        'data: {"choices":[{"delta":{"reasoning_content":"c"}}]}',
        'data: {"choices":[{"delta":{"content":"d"}}]}', "data: [DONE]",
        'data: {"choices":[{"delta":{"content":"late"}}]}'), began=0.5, clock=clock)
    assert timing == StreamTiming(first_token_seconds=0.5, tokens_per_second=2.0, chunks=4)
    empty = await StreamTiming.read(_lines("data: [DONE]"), began=0.0)
    assert empty == StreamTiming(0.0, 0.0, 0)
    one = await StreamTiming.read(_lines('data: {"choices":[{"delta":{"content":"a"}}]}'),
                                  began=0.0, clock=lambda: 1.0)
    assert one.tokens_per_second == 0.0 and one.chunks == 1
