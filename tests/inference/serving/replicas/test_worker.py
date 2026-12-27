"""``Worker``: load waits for health; a crash during startup is reported; stop ends the tree."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.inference.engines.launch import WorkerLaunch
from omnia_infer.inference.serving.replicas.worker import Worker, WorkerStartFailed
from omnia_infer.inference.serving.scheduling.placement import Seat
from tests.helpers import free_port, gpu


class FakeTree:
    def __init__(self):
        self.code = None
        self.terminated = False
        self.killed = False

    def poll(self):
        return self.code

    def terminate(self):
        self.terminated = True
        self.code = 0

    def kill(self):
        self.killed = True
        self.code = 0

    async def exited(self, within):
        return self.code is not None

    async def gone(self, within):
        return True


class FakeLauncher:
    def __init__(self, tree=None):
        self.tree = tree or FakeTree()
        self.started = []

    def start(self, launch, *, env, log):
        self.started.append((launch, env))
        return self.tree


class FakeResponse:
    def __init__(self, status_code):
        self.status_code = status_code


def _worker(tmp_path, launcher=None, meter=None):
    def launch_factory(port, device, offload):
        return WorkerLaunch(argv=("fake", "--port", str(port)))

    worker = Worker("m", launch_factory, free_port(), tmp_path,
                    launcher=launcher or FakeLauncher(), meter=meter)
    return worker


async def test_load_waits_for_health_then_returns(tmp_path, monkeypatch):
    worker = _worker(tmp_path)
    calls = {"n": 0}

    async def fake_get(url, timeout=5.0):
        calls["n"] += 1
        return FakeResponse(200 if calls["n"] >= 2 else 503)

    monkeypatch.setattr(worker, "_client", SimpleNamespace(get=fake_get))
    monkeypatch.setattr(worker, "startup_poll_seconds", 0.001)
    await worker.load(gpu(0))
    assert worker.running
    assert calls["n"] >= 2


async def test_a_crash_during_startup_raises_with_the_exit_code(tmp_path, monkeypatch):
    tree = FakeTree()
    tree.code = 1  # already exited before the first health check
    worker = _worker(tmp_path, launcher=FakeLauncher(tree))

    async def fake_get(url, timeout=5.0):
        raise OSError("not up")

    monkeypatch.setattr(worker, "_client", SimpleNamespace(get=fake_get))
    with pytest.raises(WorkerStartFailed, match="exited with code 1"):
        await worker.load(gpu(0))
    assert not worker.running


async def test_unload_terminates_then_releases_the_port(tmp_path, monkeypatch):
    worker = _worker(tmp_path)

    async def fake_get(url, timeout=5.0):
        return FakeResponse(200)

    monkeypatch.setattr(worker, "_client", SimpleNamespace(get=fake_get))
    await worker.load(gpu(0))
    assert worker.running
    await worker.unload("idle")
    assert not worker.running


async def test_idle_seconds_is_zero_until_used(tmp_path):
    worker = _worker(tmp_path)
    assert worker.idle_seconds() == 0.0


async def test_running_out_of_gpu_memory_while_starting_is_insufficient_memory(tmp_path,
                                                                               monkeypatch):
    """vLLM's warm-up dies of a CUDA OOM: ``insufficient_memory``, not a generic failure."""
    from omnia_infer.inference.engines.launch import InsufficientMemory

    class OomLauncher(FakeLauncher):
        def start(self, launch, *, env, log):
            log.write(b"INFO profiling\ntorch.OutOfMemoryError: CUDA out of memory. Tried to "
                      b"allocate 2.00 GiB\n")
            self.tree.code = 1
            return super().start(launch, env=env, log=log)

    worker = _worker(tmp_path, launcher=OomLauncher())

    async def fake_get(url, timeout=5.0):
        raise OSError("not up")

    monkeypatch.setattr(worker, "_client", SimpleNamespace(get=fake_get))
    with pytest.raises(InsufficientMemory, match="ran out of GPU memory while starting on "
                                                 "nvidia:3") as raised:
        await worker.load(gpu(3))
    assert raised.value.reason_code == "insufficient_memory"
    assert not worker.running


class TestTheLoadsItRecords:
    """``omnia_infer_loads_total`` by outcome, and the time of a successful one."""

    @staticmethod
    def _meter():
        from omnia_infer.core.telemetry import MetricRegistry
        from omnia_infer.inference.serving.metrics import ServingMetrics

        metrics = ServingMetrics(MetricRegistry())
        return metrics, metrics.for_ref(ModelRef("m", Mode.GPU))

    @staticmethod
    def _outcomes(metrics) -> dict[str, float]:
        return {labels["outcome"]: value for labels, value in metrics.loads.samples()}

    async def test_a_healthy_start_is_ok_and_timed(self, tmp_path, monkeypatch):
        metrics, meter = self._meter()
        worker = _worker(tmp_path, meter=meter)

        async def fake_get(url, timeout=5.0):
            return FakeResponse(200)

        monkeypatch.setattr(worker, "_client", SimpleNamespace(get=fake_get))
        await worker.load(gpu(0))
        assert self._outcomes(metrics) == {"ok": 1}
        [count] = [v for name, _labels, v in metrics.load_seconds.series()
                   if name.endswith("_count")]
        assert count == 1

    async def test_an_exit_during_startup_is_failed_and_not_timed(self, tmp_path, monkeypatch):
        metrics, meter = self._meter()
        tree = FakeTree()
        tree.code = 1
        worker = _worker(tmp_path, launcher=FakeLauncher(tree), meter=meter)

        async def fake_get(url, timeout=5.0):
            raise OSError("not up")

        monkeypatch.setattr(worker, "_client", SimpleNamespace(get=fake_get))
        with pytest.raises(WorkerStartFailed):
            await worker.load(gpu(0))
        assert self._outcomes(metrics) == {"failed": 1}
        assert metrics.load_seconds.series() == []

    async def test_running_out_of_memory_is_its_own_outcome(self, tmp_path):
        from omnia_infer.inference.engines.launch import InsufficientMemory

        metrics, meter = self._meter()

        def refuses(port, device, offload):
            raise InsufficientMemory("no room")

        worker = Worker("m", refuses, free_port(), tmp_path, launcher=FakeLauncher(),
                        meter=meter)
        with pytest.raises(InsufficientMemory):
            await worker.load(gpu(0))
        assert self._outcomes(metrics) == {"out_of_memory": 1}

    async def test_a_cancelled_start_is_cancelled(self, tmp_path, monkeypatch):
        metrics, meter = self._meter()
        worker = _worker(tmp_path, meter=meter)

        async def never_ready(url, timeout=5.0):
            await asyncio.Event().wait()

        monkeypatch.setattr(worker, "_client", SimpleNamespace(get=never_ready))
        loading = asyncio.create_task(worker.load(gpu(0)))
        await asyncio.sleep(0.02)
        loading.cancel()
        with pytest.raises(asyncio.CancelledError):
            await loading
        assert self._outcomes(metrics) == {"cancelled": 1}


async def test_begin_returns_its_start(tmp_path, monkeypatch):
    worker = _worker(tmp_path)

    async def healthy(url, timeout=5.0):
        return FakeResponse(200)

    monkeypatch.setattr(worker, "_client", SimpleNamespace(get=healthy))

    async def place():
        return Seat(gpu(0))

    start = worker.begin(place, 5.0)
    assert isinstance(start, asyncio.Future)
    await start
    assert worker.running


async def test_status_shows_its_port_and_its_masked_argv_while_running(tmp_path, monkeypatch):
    def launch_factory(port, device, offload):
        return WorkerLaunch(argv=("fake", "--port", str(port), "--api-key", "s3cret"))

    worker = Worker("m", launch_factory, free_port(), tmp_path, launcher=FakeLauncher())
    assert worker.status()["port"] == worker.port and worker.status()["argv"] == ()

    async def healthy(url, timeout=5.0):
        return FakeResponse(200)

    monkeypatch.setattr(worker, "_client", SimpleNamespace(get=healthy))
    await worker.load(gpu(0))
    assert worker.status()["argv"] == ("fake", "--port", str(worker.port), "--api-key", "***")
    await worker.unload("test")
    assert worker.status()["argv"] == ()


async def test_a_taken_kv_events_port_starts_nothing(tmp_path):
    """0.17: the engine's KV events endpoint is checked like its own port (an agent then says
    ``PORT_IN_USE``, and the coordinator tries other ports)."""
    import socket

    from omnia_infer.inference.engines.kv.source import EngineKvEvents
    from omnia_infer.inference.serving.replicas.worker import PortInUse

    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        kv_port = taken.getsockname()[1]
        launcher = FakeLauncher()

        def launch_factory(port, device, offload):
            return WorkerLaunch(argv=("fake",), kv_events=EngineKvEvents(
                f"tcp://127.0.0.1:{kv_port}", "vllm"))

        worker = Worker("m", launch_factory, free_port(), tmp_path, launcher=launcher)
        with pytest.raises(PortInUse, match="KV events"):
            await worker.load(gpu(0))
        assert launcher.started == []
