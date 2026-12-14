"""Fakes shared by the tests: devices with no hardware behind them, engines with no processes
behind them, a model-spec builder, and tiny GGUF files holding a real model's header keys."""

from __future__ import annotations

import asyncio
import collections
import importlib.util
import os
import random
import socket
import struct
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


#: Below every OS's ephemeral range (Linux's starts at 32768, macOS's and Windows' at 49152).
_FIXED_PORTS = range(20000, 32000)


def fixed_port() -> int:
    """A loopback port nothing listens on, outside the ephemeral range: for a port bound later
    (by a child process, or again after a restart), which a listener opened on port 0 meanwhile
    can never take, as it can take :func:`free_port`'s."""
    for port in random.sample(_FIXED_PORTS, 200):
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError("no free loopback port below the ephemeral range")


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
            worker.launch_spec = worker._launch_factory(worker.port, device, worker.offload)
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


#: ``scripts/lock_engines.py``, importable by every test that checks what it does (its manifest,
#: its argv-building, its own targets), without duplicating this by-path load.
LOCK_ENGINES = _load_lock_engines()


def lock_python_version(engine: str, os_name: str, arch: str, accelerator: str) -> tuple[int, int]:
    """The exact Python ``engine``'s ``os_name``/``arch``/``accelerator`` lock was compiled for --
    its ``[[lock]]`` row in ``deploy/deps/manifest.toml`` (D39), the one source of truth now
    that a lock's header carries only its reproduction command, not uv's full invocation (no
    absolute path, in a public repo)."""
    for row in LOCK_ENGINES.Manifest.read(LOCK_ENGINES.MANIFEST).locks(engine):
        target = LOCK_ENGINES._TARGETS[row.target]
        if (target.os_name, target.arch, target.accelerator) == (os_name, arch, accelerator):
            major, minor = row.python.split(".")
            return int(major), int(minor)
    raise LookupError(f"no manifest row for {engine} {os_name}/{arch}/{accelerator}")


#: The attention keys of Gemma 4 26B A4B's own GGUF header (the catalog's pinned file): 30 layers,
#: every sixth global (2 KV heads of 512) and the rest sliding over 1024 tokens (8 of 256).
GEMMA4_GGUF = {
    "general.architecture": "gemma4", "gemma4.block_count": 30,
    "gemma4.context_length": 262144, "gemma4.embedding_length": 2816,
    "gemma4.attention.head_count": 16,
    "gemma4.attention.head_count_kv": [8, 8, 8, 8, 8, 2] * 5,
    "gemma4.attention.key_length": 512, "gemma4.attention.value_length": 512,
    "gemma4.attention.sliding_window": 1024,
    "gemma4.attention.sliding_window_pattern": [True, True, True, True, True, False] * 5,
    "gemma4.attention.key_length_swa": 256, "gemma4.attention.value_length_swa": 256,
    "gemma4.attention.shared_kv_layers": 0,
}
#: Qwen3 4B Instruct 2507's: 36 layers of 8 KV heads of 128, all global, trained on 262144.
QWEN3_4B_GGUF = {
    "general.architecture": "qwen3", "qwen3.block_count": 36, "qwen3.context_length": 262144,
    "qwen3.embedding_length": 2560, "qwen3.attention.head_count": 32,
    "qwen3.attention.head_count_kv": 8, "qwen3.attention.key_length": 128,
    "qwen3.attention.value_length": 128,
}


def _gguf_string(text: str) -> bytes:
    data = text.encode()
    return struct.pack("<Q", len(data)) + data


def _gguf_value(value) -> tuple[int, bytes]:
    """A GGUF value type and its bytes: a bool, a uint32 (uint64 when larger), a float32, a
    string, or an array of one of those."""
    if isinstance(value, bool):
        return 7, struct.pack("<?", value)
    if isinstance(value, int):
        return (4, struct.pack("<I", value)) if value < 1 << 32 else (10, struct.pack("<Q", value))
    if isinstance(value, float):
        return 6, struct.pack("<f", value)
    if isinstance(value, str):
        return 8, _gguf_string(value)
    items = [_gguf_value(item) for item in value]
    item_type = items[0][0] if items else 4
    return 9, struct.pack("<IQ", item_type, len(items)) + b"".join(data for _, data in items)


def gguf_bytes(metadata: dict, *, version: int = 3) -> bytes:
    """A GGUF file of ``metadata`` and no tensors."""
    out = [b"GGUF", struct.pack("<IQQ", version, 0, len(metadata))]
    for key, value in metadata.items():
        kind, data = _gguf_value(value)
        out += [_gguf_string(key), struct.pack("<I", kind), data]
    return b"".join(out)


def write_gguf(path: Path, metadata: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gguf_bytes(metadata))
    return path


#: The KV keys, index and keyer's two implementations (D43): the pure-Python oracle and Rust.
KV_IMPLEMENTATIONS = ("python", "native")


def use_kv(implementation: str, monkeypatch) -> object:
    """Run the KV keys, index and keyer as ``implementation`` for one test; ``native`` is
    skipped where ``omnia_infer_kv`` does not import (or ``OMNIA_INFER_KV_NATIVE=0`` turns it
    off, as CI's fallback leg does). The native module, or None."""
    from omnia_infer.core.native import NativeKv

    module = None
    if implementation == "native":
        if os.environ.get(NativeKv.ENV, "").strip() == "0":
            pytest.skip(f"{NativeKv.ENV}=0")
        module = pytest.importorskip(NativeKv.MODULE)
    monkeypatch.setattr(NativeKv, "_loaded", module)
    monkeypatch.setattr(NativeKv, "_tried", True)
    return module


def kv_index(implementation: str, monkeypatch, clock, **bounds):
    """A pool's KV block index as ``implementation`` over ``clock``, its bounds lowered by
    ``bounds`` (``capacity``, ``speculative_capacity``, ``speculative_seconds``)."""
    from omnia_infer.inference.serving.replicas.native_kv import NativeKvIndex
    from omnia_infer.inference.serving.routing.kv_index import KvBlockIndex

    native = use_kv(implementation, monkeypatch)
    if native is None:
        return KvBlockIndex(clock, **bounds)
    return NativeKvIndex(native, clock, **bounds)
