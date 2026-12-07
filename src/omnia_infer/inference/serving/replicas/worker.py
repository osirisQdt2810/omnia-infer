"""``Worker``: one replica of one loaded model — a child process on a loopback port.

0.5's ``ProcessEngine``, split: this class owns the lifecycle (``load``, ``unload``, ``health``,
``send``, ``touch``, idle tracking); what to run is the :class:`~omnia_infer.inference.engines.
worker_launch.WorkerLaunch` an :class:`~omnia_infer.inference.engines.base.Engine` already built, started
through an injected :class:`WorkerLauncher` (:class:`LocalProcessLauncher` by default).

Holds: ``WorkerLauncher``, ``LocalProcessLauncher``, ``WorkerStartFailed``, ``Worker``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import time
from typing import IO, TYPE_CHECKING, Callable, ClassVar, Optional, Protocol

import httpx

from omnia_infer.core.process.library_path import LibraryPath
from omnia_infer.core.process.loopback_port import LoopbackPort
from omnia_infer.core.process.output import RunLog
from omnia_infer.core.process.tree import ProcessTree
from omnia_infer.inference.engines.launch import InsufficientMemory, WorkerLaunch

if TYPE_CHECKING:
    from omnia_infer.devices import Device


class WorkerLauncher(Protocol):
    """Turns a :class:`WorkerLaunch` into a running child process — the one seam ``Worker``
    starts through (Strategy, DIP; a future ``RemoteWorkerLauncher`` attaches to another
    machine's worker over HTTP instead, §4)."""

    def start(self, launch: WorkerLaunch, *, env: dict, log: IO[bytes]) -> ProcessTree: ...


class LocalProcessLauncher:
    """Starts a :class:`WorkerLaunch` as a child process on this machine."""

    process_tree: ClassVar[type[ProcessTree]] = ProcessTree.for_platform()

    def start(self, launch: WorkerLaunch, *, env: dict, log: IO[bytes]) -> ProcessTree:
        return self.process_tree.launch(list(launch.argv), env=env, stdout=log, stderr=log)


class WorkerStartFailed(RuntimeError):
    """The replica did not come up; the message names why (the run log's tail)."""


class Worker:
    """One replica: load it, forward requests to it, unload it."""

    startup_timeout_seconds: ClassVar[float] = 900.0
    startup_poll_seconds: ClassVar[float] = 2.0
    shutdown_grace_seconds: ClassVar[float] = 20.0
    kill_wait_seconds: ClassVar[float] = 5.0

    def __init__(self, model_id: str, launch_factory: Callable[[int, "Device"], "WorkerLaunch"],
                port: int, logs_dir, launcher: Optional[WorkerLauncher] = None) -> None:
        """``launch_factory(port, device)`` builds the :class:`WorkerLaunch` once the device is
        known — an engine's ``launch()`` needs it (CPU offload, the device's backend)."""
        self.model_id = model_id
        self._launch_factory = launch_factory
        self.launch_spec: Optional["WorkerLaunch"] = None
        self.port = port
        self.launcher = launcher or LocalProcessLauncher()
        self._log = RunLog(logs_dir, model_id)
        self._port = LoopbackPort(port)
        self._group: Optional["ProcessTree"] = None
        self._device: Optional["Device"] = None
        self._lock = asyncio.Lock()
        self._stopping: Optional[asyncio.Task] = None
        self._last_used = 0.0
        self._started_at = 0.0
        self._starting = False
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=10.0))

    @staticmethod
    def _say(message: str) -> None:
        with contextlib.suppress(OSError):
            print(message, flush=True)

    @property
    def running(self) -> bool:
        return self._group is not None and self._group.poll() is None

    @property
    def device(self) -> Optional["Device"]:
        return self._device if self.running else None

    def idle_seconds(self) -> float:
        return time.monotonic() - self._last_used if self._last_used else 0.0

    def status(self) -> dict:
        return {
            "model": self.model_id, "running": self.running, "starting": self._starting,
            "device": self._device.id if self.running and self._device else None,
            "idle_seconds": round(self.idle_seconds(), 1),
            "uptime_seconds": round(time.monotonic() - self._started_at, 1)
            if self.running else 0.0,
        }

    async def load(self, device: "Device") -> None:
        """Start the replica on ``device`` if it is not running; waits for health."""
        async with self._lock:
            if self.running:
                return
            if self._stopping is not None:
                await asyncio.shield(self._stopping)
            if self._group is not None:
                await self.unload("exited")
            self._say(f"[{self.model_id}] starting on {device.id}")
            self._starting = True
            try:
                await self._wait_until_ready(self._launch(device))
            except BaseException:
                await self.unload("startup failed")
                raise
            finally:
                self._starting = False

    def _launch(self, device: "Device") -> "ProcessTree":
        if not self._port.is_free():
            raise WorkerStartFailed(f"port {self.port} is in use (a leftover worker?); "
                                    f"nothing was started for {self.model_id!r}")
        self.launch_spec = self._launch_factory(self.port, device)
        env = dict(os.environ)
        env.update(self.launch_spec.env)
        env.update(dict(device.env))
        env = LibraryPath.prepend(env, self.launch_spec.library_dirs)
        with self._log.run(device.id) as log:
            group = self.launcher.start(self.launch_spec, env=env, log=log)
        self._group, self._device = group, device
        self._started_at = self._last_used = time.monotonic()
        return group

    async def _wait_until_ready(self, group: "ProcessTree") -> None:
        deadline = time.monotonic() + self.startup_timeout_seconds
        url = f"http://127.0.0.1:{self.port}{self.launch_spec.health_path}"
        while time.monotonic() < deadline:
            ready = False
            with contextlib.suppress(Exception):
                ready = (await self._client.get(url, timeout=5.0)).status_code == 200
            if self._group is not group:
                raise WorkerStartFailed(f"{self.model_id!r} was stopped while starting")
            code = group.poll()
            if code is not None:
                self._raise_out_of_memory()
                raise WorkerStartFailed(self._exit_message(code))
            if ready:
                return
            await asyncio.sleep(self.startup_poll_seconds)
        raise WorkerStartFailed(f"{self.model_id!r} did not become ready within "
                                f"{self.startup_timeout_seconds:.0f}s")

    def _raise_out_of_memory(self) -> None:
        """A start (warm-up included) that died of a CUDA out-of-memory is ``InsufficientMemory``
        (``gpu_unavailable``, ``insufficient_memory``), not a generic engine failure."""
        failure = self._log.failure()
        if failure.out_of_device_memory:
            where = self._device.id if self._device is not None else "its device"
            raise InsufficientMemory(
                f"{self.model_id!r} ran out of GPU memory while starting on {where}: "
                f"{failure.summary()}; see logs/{self.model_id}.log")

    def _exit_message(self, code: int) -> str:
        said = self._log.failure_summary()
        why = f": {said}" if said else ""
        return (f"{self.model_id!r} exited with code {code} during startup{why}; see "
               f"logs/{self.model_id}.log")

    async def unload(self, reason: str) -> None:
        """End the process tree; returns once nothing of it is left."""
        group, self._group = self._group, None
        device, self._device = self._device, None
        if group is not None:
            self._stopping = asyncio.ensure_future(self._end(group, device, reason))
        if self._stopping is not None:
            await asyncio.shield(self._stopping)

    async def _end(self, group: "ProcessTree", device, reason: str) -> None:
        try:
            group.terminate()
            self._say(f"[{self.model_id}] stopping"
                     f" ({device.id if device else '?'}): {reason}")
            if not await group.exited(within=self.shutdown_grace_seconds):
                group.kill()
                await group.exited(within=self.kill_wait_seconds)
            await group.gone(within=self.kill_wait_seconds)
            await self._port.released(within=1.0)
        except asyncio.CancelledError:
            group.kill()
            raise
        finally:
            if self._stopping is asyncio.current_task():
                self._stopping = None

    def health(self) -> bool:
        return self.running

    #: Hop-by-hop headers (RFC 7230 §6.1), plus ``Host`` and ``Content-Length``: framing of the
    #: INBOUND request, never to be replayed onto the outbound one. httpx computes its own
    #: Content-Length from the (possibly rewritten, so differently sized) body; Host/Connection
    #: belong to the client's own connection, not this loopback one to the worker.
    _DROP_HEADERS: ClassVar[frozenset] = frozenset({
        "content-length", "host", "connection", "keep-alive", "proxy-authenticate",
        "proxy-authorization", "te", "trailer", "transfer-encoding", "upgrade"})

    async def send(self, method: str, path: str, body: bytes, headers: dict) -> httpx.Response:
        """Forward one request; the idle clock resets on the way in AND out."""
        self._last_used = time.monotonic()
        try:
            forwarded = {k: v for k, v in headers.items() if k.lower() not in self._DROP_HEADERS}
            request = self._client.build_request(
                method, f"http://127.0.0.1:{self.port}{path}", content=self._rewritten(body),
                headers=forwarded)
            response = await self._client.send(request, stream=True)
            if "text/event-stream" in response.headers.get("content-type", ""):
                return response
            try:
                await response.aread()
            finally:
                await response.aclose()
            return response
        finally:
            self._last_used = time.monotonic()

    def _rewritten(self, body: bytes) -> bytes:
        """Set the request's ``model`` to this worker's own: an unknown id reaches the engine
        under a name it knows, instead of the engine's own 404."""
        if not self.model_id or body[:256].lstrip()[:1] != b"{":
            return body
        try:
            payload = json.loads(body)
        except ValueError:
            return body
        if not isinstance(payload, dict):
            return body
        payload["model"] = self.model_id
        return json.dumps(payload).encode()

    def touch(self) -> None:
        self._last_used = time.monotonic()

    async def stop_if_idle(self, timeout_seconds: float) -> bool:
        if not self.running or not self._last_used or self.idle_seconds() < timeout_seconds:
            return False
        async with self._lock:
            if self.running and self.idle_seconds() >= timeout_seconds:
                await self.unload(f"idle for {self.idle_seconds() / 60:.1f} min")
                return True
        return False
