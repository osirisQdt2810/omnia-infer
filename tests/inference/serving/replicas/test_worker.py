"""``Worker``: load waits for health; a crash during startup is reported; stop ends the tree."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from omnia_infer.inference.engines.launch import WorkerLaunch
from omnia_infer.inference.serving.replicas.worker import Worker, WorkerStartFailed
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


def _worker(tmp_path, launcher=None):
    def launch_factory(port, device, offload):
        return WorkerLaunch(argv=("fake", "--port", str(port)))

    worker = Worker("m", launch_factory, free_port(), tmp_path,
                    launcher=launcher or FakeLauncher())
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
