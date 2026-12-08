"""Fakes shared by the tests: devices with no hardware behind them, engines with no processes
behind them, and a model-spec builder."""

from __future__ import annotations

import asyncio
import collections
import importlib.util
import os
import socket
import sys
import time
from pathlib import Path

import pytest

from omnia_infer.core.home import ModelSpec
from omnia_infer.devices import Device, DeviceProbe
from omnia_infer.devices.machine import CpuLoad

#: What only Linux and macOS have: process groups and their signals, file modes, SIGHUP.
posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX only")
#: What only Windows has: job objects.
windows_only = pytest.mark.skipif(sys.platform != "win32", reason="Windows only")

#: A process that ignores SIGTERM, as a hung shutdown does: only SIGKILL ends it. It prints
#: "ready" once the SIGTERM would be ignored, to its log.
IGNORES_SIGTERM = [sys.executable, "-c", "import signal, time; "
                   "signal.signal(signal.SIGTERM, signal.SIG_IGN); print('ready', flush=True); "
                   "time.sleep(60)"]


def group_alive(group: int) -> bool:
    """Whether any process in ``group`` is alive. macOS answers EPERM, not ESRCH, for a group
    left with zombies only."""
    try:
        os.killpg(group, 0)
    except (ProcessLookupError, PermissionError):
        return False
    return True


def free_port() -> int:
    """A loopback port nothing listens on, for a test that starts a real process."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def gpu(index, used=10, util=0, busy=False, total=24564, backend="nvidia"):
    return Device(backend=backend, index=index, name="A5000", memory_total_mib=total,
                  memory_used_mib=used, utilization_pct=util, has_compute_apps=busy,
                  env=(("CUDA_VISIBLE_DEVICES", str(index)),))


class _FakeProbe(DeviceProbe):
    registry_name = "nvidia"

    def __init__(self, devices=None):
        self.devices = list(devices if devices is not None else [gpu(7)])

    @classmethod
    def available(cls):
        return True

    def list_devices(self):
        return list(self.devices)


def fake_probe(devices=None, backend="nvidia"):
    """A probe reporting ``devices`` as if it were ``backend``'s.

    A subclass per call, not one shared class: engines read the backend off the probe's CLASS,
    so setting it on a shared class would silently change every probe a test already holds.
    """
    probe_class = type(f"Fake{backend.title()}Probe", (_FakeProbe,), {"registry_name": backend})
    return probe_class(devices)


def spec(id="omnia-local", kind="text", engine="vllm", port=8722, required_mib=0,
         when_cpu_busy=None, **options):
    options.setdefault("model", "test/model")
    return ModelSpec(id=id, kind=kind, engine=engine, port=port, required_mib=required_mib,
                     options=options, when_cpu_busy=when_cpu_busy)


def cpu(load, cpus=48, busy_from=0.7):
    """The host's CPU load as a probe would read it: ``cpu(40)`` is busy, ``cpu(4)`` free."""
    return CpuLoad(load=load, cpus=cpus, busy_from=busy_from)


class FakeGroup:
    """Stands in for a model's processes: alive until something ends them."""

    def __init__(self):
        self.code = None

    def poll(self):
        return self.code


def _open_gate() -> asyncio.Event:
    gate = asyncio.Event()
    gate.set()
    return gate


class FakeWorkers:
    """Patches :class:`~omnia_infer.inference.serving.replicas.worker.Worker` for one test: no
    process ever starts. A load "launches" at once and is ready when its model's ``ready`` gate
    is open; a request waits for its model's ``reply`` gate, then answers ``"<model> on
    <device>"``. Every gate starts open; close one to hold a model loading or busy. Records each
    launch ``(model, device, offload)`` and each unload, in order."""

    def __init__(self, monkeypatch):
        from omnia_infer.inference.serving.replicas.worker import Worker

        self.launched: list[tuple[str, str, float]] = []
        self.unloaded: list[str] = []
        self.ready: dict[str, asyncio.Event] = collections.defaultdict(_open_gate)
        self.reply: dict[str, asyncio.Event] = collections.defaultdict(_open_gate)
        fakes = self

        def launch(worker, device):
            fakes.launched.append((worker.model_id, device.id, worker.offload))
            worker._group, worker._device = FakeGroup(), device
            worker._started_at = worker._last_used = time.monotonic()
            return worker._group

        async def wait_until_ready(worker, group):
            await fakes.ready[worker.model_id].wait()

        async def unload(worker, reason):
            if worker._group is not None:
                fakes.unloaded.append(worker.model_id)
            worker._group = worker._device = None

        async def send(worker, method, path, body, headers):
            worker._last_used = time.monotonic()
            device = worker._device.id
            await fakes.reply[worker.model_id].wait()
            worker._last_used = time.monotonic()
            return f"{worker.model_id} on {device}"

        monkeypatch.setattr(Worker, "_launch", launch)
        monkeypatch.setattr(Worker, "_wait_until_ready", wait_until_ready)
        monkeypatch.setattr(Worker, "unload", unload)
        monkeypatch.setattr(Worker, "send", send)

    def hold(self, gates: dict, model_id: str) -> None:
        """Close ``model_id``'s gate in ``gates`` (``ready`` or ``reply``)."""
        gates[model_id] = asyncio.Event()

    def models_launched(self) -> list[str]:
        return [model for model, _device, _offload in self.launched]


async def until(condition, timeout=10.0):
    """Wait for ``condition()`` to hold, failing the test after ``timeout`` seconds."""
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out waiting"
        await asyncio.sleep(0.01)


def _load_lock_engines():
    """``scripts/lock_engines.py``, loaded by path -- it is a release-time tool, not a package
    under ``src/``, so it cannot be ``import``ed by name."""
    path = Path(__file__).resolve().parent.parent / "scripts" / "lock_engines.py"
    spec = importlib.util.spec_from_file_location("lock_engines", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


#: ``scripts/lock_engines.py``, importable by every test that checks what it does (its MANIFEST,
#: its argv-building, its own targets), without duplicating this by-path load.
LOCK_ENGINES = _load_lock_engines()


def lock_python_version(engine: str, os_name: str, arch: str, accelerator: str) -> tuple[int, int]:
    """The exact Python ``scripts/lock_engines.py`` compiled ``engine``'s ``os_name``/``arch``/
    ``accelerator`` lock for -- its own manifest row, the one remaining source of truth now that
    a lock's header carries only its reproduction command, not uv's full invocation (no absolute
    path, in a public repo)."""
    for key, python_version, _requirements, _extra_index in LOCK_ENGINES.MANIFEST[engine].rows:
        target = LOCK_ENGINES._TARGETS[key]
        if (target.os_name, target.arch, target.accelerator) == (os_name, arch, accelerator):
            major, minor = python_version.split(".")
            return int(major), int(minor)
    raise LookupError(f"no manifest row for {engine} {os_name}/{arch}/{accelerator}")
