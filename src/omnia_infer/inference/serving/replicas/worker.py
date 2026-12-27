"""``Worker``: one replica of one loaded model — a child process on a loopback port.

It is the replica process the node agent (``LocalAgent``) supervises, and in phase 1 also the
pool's data handle: requests go straight to it (§5.3, "direct to replica"). It starts through
the seat placement found (``Seat.take``): the seat's agent orders the load, and the agent calls
:meth:`Worker.load` here.

In phase 2 (``serve --agents per-gpu``) the coordinator keeps one ``Worker`` per replica as its
handle, while an agent process runs the replica with a ``Worker`` of its own. Loaded with a
``host`` (the agent session holding the device), it takes a fresh loopback port, builds the
launch, and orders the run there (:meth:`Worker._run_on`): its process half is then a
``ReplicaRun`` driven by the agent's events, and requests still go straight to the engine's
port. The lock, the launch, the generation, the meter, :meth:`send`, idle time and status stay
here, the same in both phases.

On another machine (phase 3) the run has a ``target``, its node agent's proxy: :meth:`send` goes
there with the run's headers, and a request the proxy says never reached the engine (or that
could not connect) is :class:`NotForwarded`, which the pool may send again. A port the node
has taken is tried once more on another one.

0.5's ``ProcessEngine``, split: this class owns the lifecycle (``load``, ``unload``, ``health``,
``send``, idle tracking, its start: :meth:`Worker.begin`/:meth:`Worker.started`, its
``generation``, counted up at each launch); what to run is
the :class:`~omnia_infer.inference.engines.launch.WorkerLaunch` an
:class:`~omnia_infer.inference.engines.base.Engine` already built, started through an injected
:class:`WorkerLauncher` (:class:`LocalProcessLauncher` by default).

Holds: ``WorkerLauncher``, ``LocalProcessLauncher``, ``WorkerStartFailed``, ``PortInUse``,
``Worker`` and ``WorkerRun`` (one run of a worker, as the prompt keyer asks it).
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import logging
import os
import time
from typing import IO, TYPE_CHECKING, Awaitable, Callable, ClassVar, Optional, Protocol

import httpx

from omnia_infer.core.process.library_path import LibraryPath
from omnia_infer.core.process.loopback_port import LoopbackPort
from omnia_infer.core.process.output import RunLog
from omnia_infer.core.process.tree import ProcessTree
from omnia_infer.inference.agents.messages import LoadOrder
from omnia_infer.inference.agents.node import NotForwarded, PortTaken, ReplicaStartFailed
from omnia_infer.inference.agents.protocol import UNSENT_HEADER
from omnia_infer.inference.engines.launch import InsufficientMemory, WorkerLaunch
from omnia_infer.inference.serving.metrics import RefMeter
from omnia_infer.inference.serving.replicas.forwarding import ForwardedRequest
from omnia_infer.inference.serving.replicas.request_queue import LoadTimeout

if TYPE_CHECKING:
    from omnia_infer.devices import Device
    from omnia_infer.inference.agents.supervisor import ReplicaHost, ReplicaRun, ReplicaTarget
    from omnia_infer.inference.serving.scheduling.placement import Seat

_LOG = logging.getLogger(__name__)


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


class WorkerStartFailed(ReplicaStartFailed):
    """The replica did not come up; the message names why (the run log's tail)."""


class PortInUse(WorkerStartFailed, PortTaken):
    """Its loopback port is taken: nothing was started (an agent says ``PORT_IN_USE``)."""


class Worker:
    """One replica: load it, forward requests to it, unload it."""

    startup_timeout_seconds: ClassVar[float] = 900.0
    startup_poll_seconds: ClassVar[float] = 2.0
    shutdown_grace_seconds: ClassVar[float] = 20.0
    kill_wait_seconds: ClassVar[float] = 5.0
    #: Numbers every replica this process makes, so each one's id is unique here.
    _ids: ClassVar[itertools.count] = itertools.count(1)

    def __init__(self, model_id: str,
                launch_factory: Callable[[int, "Device", float], "WorkerLaunch"],
                port: int, logs_dir, launcher: Optional[WorkerLauncher] = None,
                meter: Optional[RefMeter] = None) -> None:
        """``launch_factory(port, device, offload)`` builds the :class:`WorkerLaunch` once the
        device is known — an engine's ``launch()`` needs it (the device's backend), and the
        share of the weights placement kept in system RAM (``offload``, 0..1). ``meter``: what
        each load's outcome and duration are recorded into (its pool's)."""
        self.model_id = model_id
        #: Its name on its node agent's reports and orders: ``<model id>#<n>``.
        self.replica_id = f"{model_id}#{next(Worker._ids)}"
        #: How many times it has been launched: each run is a fresh cache, so the router keys
        #: what it remembers by ``<replica id>/<generation>``.
        self.generation = 0
        self._launch_factory = launch_factory
        self.launch_spec: Optional["WorkerLaunch"] = None
        self.port = port
        self.launcher = launcher or LocalProcessLauncher()
        self.meter = meter or RefMeter.detached(model_id)
        self._log = RunLog(logs_dir, model_id)
        self._port = LoopbackPort(port)
        #: Its run: a process tree here, or a run on an agent process.
        self._group: Optional["ProcessTree | ReplicaRun"] = None
        self._device: Optional["Device"] = None
        self._lock = asyncio.Lock()
        self._stopping: Optional[asyncio.Task] = None
        self._last_used = 0.0
        self._started_at = 0.0
        self._starting = False
        #: The share of its weights in system RAM rather than on its GPU, for this run.
        self.offload = 0.0
        #: Streamed replies still being relayed: in flight until their last chunk.
        self.streams = 0
        #: Called when a streamed reply ends (the pool's own change signal).
        self.on_release: Callable[[], None] = lambda: None
        #: Its agent drains (1.0): never chosen, unloaded once idle; cleared when it stops.
        self.retiring = False
        self._start: Optional[asyncio.Future] = None
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=10.0))

    @property
    def running(self) -> bool:
        return self._group is not None and self._group.poll() is None

    @property
    def device(self) -> Optional["Device"]:
        return self._device if self.running else None

    def address(self) -> tuple[str, bool]:
        """Where its requests go: ``(base URL, proxied)``, its node agent's proxy for a run on
        another machine, else its loopback port."""
        target: Optional["ReplicaTarget"] = getattr(self._group, "target", None)
        if target is not None:
            return target.url(""), True
        return f"http://127.0.0.1:{self.port}", False

    @property
    def pid(self) -> int:
        """Its run's leader (on POSIX also its group's id); 0 when there is none."""
        return getattr(self._group, "pid", 0) if self._group is not None else 0

    @property
    def ended(self) -> bool:
        """Whether its run ended without being stopped: it crashed, or its agent was lost."""
        return self._group is not None and self._group.poll() is not None

    def idle_seconds(self) -> float:
        return time.monotonic() - self._last_used if self._last_used else 0.0

    @property
    def loading(self) -> bool:
        """Whether its process is being started and is not ready yet (its start's second
        half; :attr:`starting` also covers the wait for a seat)."""
        return self._starting

    @property
    def starting(self) -> bool:
        """Whether its start (placement, then the load) is under way."""
        return self._start is not None and not self._start.done()

    def begin(self, place: Callable[[], Awaitable["Seat"]],
              wait_seconds: float) -> "asyncio.Future[None]":
        """Start this replica in the background: ``place()`` finds it a seat within
        ``wait_seconds`` (or :class:`LoadTimeout`), then it loads there. Every request waiting
        for it awaits :meth:`started`; none places it a second time. Returns the start."""
        self._start = asyncio.ensure_future(self._run_start(place, wait_seconds))
        # A start every waiter gave up on still ends somewhere: never an unretrieved exception.
        self._start.add_done_callback(lambda done: done.cancelled() or done.exception())
        return self._start

    @property
    def start(self) -> Optional["asyncio.Future[None]"]:
        """The last start :meth:`begin` began (None before any)."""
        return self._start

    async def started(self) -> None:
        """Once the start under way (if any) has ended; re-raises its failure."""
        if self._start is not None:
            await asyncio.shield(self._start)

    async def _run_start(self, place: Callable[[], Awaitable["Seat"]],
                         wait_seconds: float) -> None:
        try:
            seat = await asyncio.wait_for(place(), timeout=wait_seconds)
        except asyncio.TimeoutError:
            raise LoadTimeout(f"no room to load {self.model_id!r} within {wait_seconds:.0f}s; "
                              "try again shortly") from None
        try:
            await seat.take(self)
        finally:
            seat.release()

    def status(self) -> dict:
        """Its state; ``argv`` is what it was started with, secrets masked (``()`` while it
        does not run)."""
        shown = (self.launch_spec.shown_argv()
                 if self.running and self.launch_spec is not None else ())
        return {
            "model": self.model_id, "running": self.running, "starting": self._starting,
            "device": self._device.id if self.running and self._device else None,
            "port": self.port, "argv": shown,
            "offload": self.offload if self.running else 0.0,
            "idle_seconds": round(self.idle_seconds(), 1),
            "uptime_seconds": round(time.monotonic() - self._started_at, 1)
            if self.running else 0.0,
        }

    async def load(self, device: "Device", *, offload: float = 0.0,
                   launched: Optional[Callable[[], None]] = None,
                   host: Optional["ReplicaHost"] = None) -> None:
        """Start the replica on ``device`` (``offload`` of its weights in system RAM) if it is
        not running; waits for health. ``launched()`` is called once its process has started:
        from then on it counts on its device (placement's turn may pass to the next load).
        ``host``: the agent process to run it on (phase 2); None runs it here."""
        async with self._lock:
            if self.running:
                return
            if self._stopping is not None:
                await asyncio.shield(self._stopping)
            if self._group is not None:
                await self.unload("exited")
            _LOG.info("[%s] starting on %s", self.model_id, device.id)
            self._starting = True
            began, outcome = time.perf_counter(), "failed"
            try:
                self.offload = offload
                if host is not None:
                    await self._run_on(host, device, launched)
                else:
                    self.generation += 1
                    group = self._launch(device)
                    if launched is not None:
                        launched()
                    await self._wait_until_ready(group)
                outcome = "ok"
            except BaseException as exc:
                outcome = self._outcome_of(exc)
                await self.unload("startup failed")
                raise
            finally:
                self._starting = False
                self.meter.loaded(outcome, time.perf_counter() - began)

    @staticmethod
    def _outcome_of(exc: BaseException) -> str:
        """How a failed start ended, for ``omnia_infer_loads_total``."""
        if isinstance(exc, InsufficientMemory):
            return "out_of_memory"
        if isinstance(exc, asyncio.CancelledError):
            return "cancelled"
        return "failed"

    async def _run_on(self, host: "ReplicaHost", device: "Device",
                      launched: Optional[Callable[[], None]]) -> None:
        """Order this run on ``host``, on a fresh port (a lost agent's engine may still hold the
        last one), and wait until it is ready, within :attr:`startup_timeout_seconds`. A port
        the host finds taken (another machine, whose ports this one cannot see) is tried once
        more on another."""
        try:
            await self._run_once_on(host, device, launched)
        except PortTaken as exc:
            _LOG.info("[%s] %s; trying another port", self.model_id, exc)
            await self._run_once_on(host, device, launched)

    async def _run_once_on(self, host: "ReplicaHost", device: "Device",
                           launched: Optional[Callable[[], None]]) -> None:
        self.port = LoopbackPort.any_free(besides=(self.port,))
        self._port = LoopbackPort(self.port)
        self.launch_spec = self._launch_factory(self.port, device, self.offload)
        self.generation += 1
        run = host.start(LoadOrder(self.replica_id, device, self.offload, model=self.model_id,
                                   generation=self.generation, port=self.port),
                         self.launch_spec)
        self._group, self._device = run, device
        self._started_at = self._last_used = time.monotonic()

        async def started() -> None:
            await run.spawned()
            if launched is not None:
                launched()
            await run.ready()

        try:
            await asyncio.wait_for(started(), self.startup_timeout_seconds)
        except asyncio.TimeoutError:
            raise WorkerStartFailed(f"{self.model_id!r} did not become ready within "
                                    f"{self.startup_timeout_seconds:.0f}s") from None

    def _launch(self, device: "Device") -> "ProcessTree":
        if not self._port.is_free():
            raise PortInUse(f"port {self.port} is in use (a leftover worker?); "
                            f"nothing was started for {self.model_id!r}")
        self.launch_spec = self._launch_factory(self.port, device, self.offload)
        kv_port = (self.launch_spec.kv_events.port
                   if self.launch_spec.kv_events is not None else None)
        if kv_port and not LoopbackPort(kv_port).is_free():
            raise PortInUse(f"port {kv_port} (its KV events) is in use; nothing was started "
                            f"for {self.model_id!r}")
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
        self.retiring = False
        if group is not None:
            self._stopping = asyncio.ensure_future(self._end(group, device, reason))
        if self._stopping is not None:
            await asyncio.shield(self._stopping)

    async def _end(self, group: "ProcessTree", device, reason: str) -> None:
        try:
            group.terminate()
            _LOG.info("[%s] stopping (%s): %s", self.model_id, device.id if device else "?",
                      reason)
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

    async def send(self, method: str, path: str, body: bytes, headers: dict) -> httpx.Response:
        """Forward one request; the idle clock resets on the way in AND out.

        Raises:
            NotForwarded: its node's proxy could not be reached, or says nothing reached the
                engine (a run on another machine only).
            httpx.ConnectError: it has no run now (unloaded meanwhile, by a drain or the idle
                reaper): never its old loopback port, which another listener may own by now.
        """
        if self._group is None:
            raise httpx.ConnectError(f"{self.replica_id} is not running")
        self._last_used = time.monotonic()
        try:
            forwarded = httpx.Headers(ForwardedRequest.headers(headers))
            target: Optional["ReplicaTarget"] = getattr(self._group, "target", None)
            if target is None:
                request = self._client.build_request(
                    method, f"http://127.0.0.1:{self.port}{path}",
                    content=ForwardedRequest.body(body, self.model_id), headers=forwarded)
                response = await self._client.send(request, stream=True)
            else:
                response = await self._send_to(target, method, path, body, forwarded)
            if "text/event-stream" in response.headers.get("content-type", ""):
                self.streams += 1
                return response
            try:
                await response.aread()
            finally:
                await response.aclose()
            return response
        finally:
            self._last_used = time.monotonic()

    async def _send_to(self, target: "ReplicaTarget", method: str, path: str, body: bytes,
                       forwarded: httpx.Headers) -> httpx.Response:
        """One request through its node's proxy; :class:`NotForwarded` when nothing reached the
        engine. The run's own headers replace any of the same name, whatever its case: one
        ``Authorization``, the node's data token."""
        headers = httpx.Headers(forwarded)
        for name, value in target.headers().items():
            headers[name] = value
        request = target.client.build_request(method, target.url(path),
                                              content=ForwardedRequest.body(body, self.model_id),
                                              headers=headers)
        try:
            response = await target.client.send(request, stream=True)
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            target.unreachable()
            raise NotForwarded(f"{self.model_id!r}: its node could not be reached: {exc}") \
                from exc
        target.reached()
        if response.headers.get(UNSENT_HEADER) == "1":
            await response.aclose()
            raise NotForwarded(f"{self.model_id!r}: its node did not forward the request "
                               f"({response.status_code})")
        return response

    def touch(self) -> None:
        """A request it served (sent from elsewhere: a gateway worker process) began or ended:
        the idle clock restarts from now, as :meth:`send` restarts it."""
        self._last_used = time.monotonic()

    def route_headers(self) -> dict[str, str]:
        """What a request sent from elsewhere carries to this run's node proxy (its data token
        and run name, as :meth:`send` sends them); none for a run on this machine."""
        target: Optional["ReplicaTarget"] = getattr(self._group, "target", None)
        return dict(target.headers()) if target is not None else {}

    def answered(self, reached: bool) -> None:
        """A request sent from elsewhere to this run's node proxy reached it, or could not
        connect (counted toward losing the node, as :meth:`send` counts it)."""
        target: Optional["ReplicaTarget"] = getattr(self._group, "target", None)
        if target is None:
            return
        if reached:
            target.reached()
        else:
            target.unreachable()

    def finish_stream(self) -> None:
        """A streamed reply :meth:`send` returned has ended: no longer in flight, and the idle
        clock restarts from now."""
        self.streams = max(0, self.streams - 1)
        self._last_used = time.monotonic()
        self.on_release()

    async def stop_if_idle(self, timeout_seconds: float) -> bool:
        if not self.running or not self._last_used or self.idle_seconds() < timeout_seconds:
            return False
        async with self._lock:
            if self.running and self.idle_seconds() >= timeout_seconds:
                await self.unload(f"idle for {self.idle_seconds() / 60:.1f} min")
                return True
        return False


class WorkerRun:
    """One run of ``worker`` (its generation now), as the prompt keyer asks it (an ``Engine``):
    a tokenize sent once that run has ended or retired (a deferred fallback or shadow check) is
    refused, never sent to the worker's next run or to a port another listener may own by now."""

    def __init__(self, worker: Worker) -> None:
        self._worker, self._generation = worker, worker.generation

    @property
    def replica_id(self) -> str:
        return self._worker.replica_id

    async def send(self, method: str, path: str, body: bytes, headers: dict) -> httpx.Response:
        """``worker.send`` while this run is still its ready one.

        Raises:
            httpx.ConnectError: the run is over (or retiring): nothing was sent.
        """
        worker = self._worker
        if worker.generation != self._generation or not worker.running or worker.retiring:
            raise httpx.ConnectError(f"{worker.replica_id}'s run {self._generation} is over")
        return await worker.send(method, path, body, headers)
