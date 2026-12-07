"""Fakes shared by the tests: devices with no hardware behind them, engines with no processes
behind them, and a model-spec builder."""

from __future__ import annotations

import asyncio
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


def fake_lifecycle(engine, *, ready=True, on_launch=None):
    """Give ``engine`` fake processes; returns the ids of the devices it is launched on.

    ``on_launch(device)`` runs at each launch: a fake probe can then show the device as taken.
    """
    launched = []

    def launch(device):
        launched.append(device.id)
        if on_launch is not None:
            on_launch(device)
        engine._group = FakeGroup()
        engine._device = device
        engine._started_at = engine._last_used = time.monotonic()
        return engine._group

    async def wait_ready(group):
        if not ready:
            raise RuntimeError("exited with code 1 during startup")

    async def stop(reason):
        if engine._group is not None:
            engine._group.code = 0
        engine._group = engine._device = None

    engine._launch, engine._wait_until_ready, engine.stop = launch, wait_ready, stop
    return launched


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
