"""``Replica``: one replica of one model, as the coordinator holds it.

It starts through the seat placement found (``Seat.take``): the seat's agent carries out the load,
and calls :meth:`Replica.load` here with the ``ReplicaHost`` its device lives on. The run
(``ReplicaRun``) is a process of that host: in this process, in an agent process of this machine,
or on another machine; this class never touches a process itself. It keeps what is the same for
all three: the launch, the port, the generation, the meter, where its requests go
(:attr:`Replica.target`: its engine on loopback, or its node agent's proxy), idle time and status.
It sends none itself: who has a place in it does.

Holds: ``Replica`` and ``CurrentRun`` (one run of a replica, as the prompt keyer asks it).
"""

from __future__ import annotations

import asyncio
import itertools
import logging
import time
from typing import TYPE_CHECKING, Awaitable, Callable, ClassVar, Optional

import httpx

from omnia_infer.coordinator.metrics import RefMeter
from omnia_infer.core.contracts.admission.grant import Target
from omnia_infer.core.contracts.admission.refusals import InsufficientMemory, LoadTimeout
from omnia_infer.core.contracts.agent.messages import LoadOrder
from omnia_infer.core.contracts.agent.node import PortTaken, ReplicaStartFailed
from omnia_infer.core.contracts.agent.protocol import ENGINE_CONNECTION_HEADER
from omnia_infer.core.process.loopback_port import LoopbackPort

if TYPE_CHECKING:
    from omnia_infer.coordinator.placement.placement import Seat
    from omnia_infer.core.contracts.agent.supervising import ReplicaHost, ReplicaRun
    from omnia_infer.core.contracts.engine.launch import WorkerLaunch
    from omnia_infer.core.devices import Device

_LOG = logging.getLogger(__name__)


class Replica:
    """Load it, say where its requests go, unload it."""

    startup_timeout_seconds: ClassVar[float] = 900.0
    #: Numbers every replica this process makes, so each one's id is unique here.
    _ids: ClassVar[itertools.count] = itertools.count(1)

    def __init__(self, model_id: str,
                 launch_factory: Callable[[int, "Device", float], "WorkerLaunch"],
                 meter: Optional[RefMeter] = None, *, keeps_connections: bool = True) -> None:
        """``launch_factory(port, device, offload)`` builds the :class:`WorkerLaunch` once the
        device is known — an engine's ``launch()`` needs it (the device's backend), and the
        share of the weights placement kept in system RAM (``offload``, 0..1). ``meter``: what
        each load's outcome and duration are recorded into (its pool's). ``keeps_connections``:
        False: each request gets a connection to the engine of its own (``Engine``)."""
        self.model_id = model_id
        #: Its name on its node agent's reports and orders: ``<model id>#<n>``.
        self.replica_id = f"{model_id}#{next(Replica._ids)}"
        #: How many times it has been launched: each run is a fresh cache, so the router keys
        #: what it remembers by ``<replica id>/<generation>``.
        self.generation = 0
        self._launch_factory = launch_factory
        self._keeps_connections = keeps_connections
        self.launch_spec: Optional["WorkerLaunch"] = None
        #: The loopback port of its run (the last one's, once stopped; 0 before the first).
        self.port = 0
        self.meter = meter or RefMeter.detached(model_id)
        self._run: Optional["ReplicaRun"] = None
        #: The run being stopped, or the last one that was.
        self._last: Optional["ReplicaRun"] = None
        self._device: Optional["Device"] = None
        self._lock = asyncio.Lock()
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
        return self._run is not None and self._run.poll() is None

    @property
    def device(self) -> Optional["Device"]:
        return self._device if self.running else None

    @property
    def target(self) -> Target:
        """Where its requests go, and what each carries besides the client's own headers: its
        engine's loopback port; or its node agent's proxy, with the data token and the run's name.
        An engine that keeps no connection is told that each is the only one."""
        door = self._run.target if self._run is not None else None
        if door is None:
            return Target(f"http://127.0.0.1:{self.port}", self._client, headers={}
                          if self._keeps_connections else {"Connection": "close"})
        ours = {} if self._keeps_connections else {ENGINE_CONNECTION_HEADER: "close"}
        return Target(door.base_url, door.client, True, {**door.headers, **ours})

    @property
    def pid(self) -> int:
        """Its run's leader (on POSIX also its group's id); 0 when there is none."""
        return self._run.pid if self._run is not None else 0

    @property
    def ended(self) -> bool:
        """Whether its run ended without being stopped: it crashed, or its agent was lost."""
        return self._run is not None and self._run.poll() is not None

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

    async def load(self, host: "ReplicaHost", device: "Device", *, offload: float = 0.0,
                   launched: Optional[Callable[[], None]] = None) -> None:
        """Run it on ``host``'s ``device`` (``offload`` of its weights in system RAM) if it is not
        running; returns once it serves. ``launched()`` is called once its process has started:
        from then on it counts on its device (placement's turn may pass to the next load)."""
        async with self._lock:
            if self.running:
                return
            if self._run is not None:
                await self.unload("exited")
            elif self._last is not None:
                await self._last.end("exited")
            _LOG.info("[%s] starting on %s", self.model_id, device.id)
            self._starting = True
            began, outcome = time.perf_counter(), "failed"
            try:
                self.offload = offload
                await self._run_on(host, device, launched)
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
        """Order a run on ``host``, on a fresh port (a lost agent's engine may still hold the
        last one), and wait until it serves, within :attr:`startup_timeout_seconds`. When the
        host finds the port taken, once more on another."""
        try:
            await self._run_once_on(host, device, launched)
        except PortTaken as exc:
            _LOG.info("[%s] %s; trying another port", self.model_id, exc)
            await self._run_once_on(host, device, launched)

    async def _run_once_on(self, host: "ReplicaHost", device: "Device",
                           launched: Optional[Callable[[], None]]) -> None:
        self.port = LoopbackPort.any_free(besides=(self.port,))
        self.launch_spec = self._launch_factory(self.port, device, self.offload)
        self.generation += 1
        run = host.start(LoadOrder(self.replica_id, device, self.offload, model=self.model_id,
                                   generation=self.generation, port=self.port),
                         self.launch_spec)
        self._run, self._device = run, device
        self._started_at = self._last_used = time.monotonic()

        async def started() -> None:
            await run.spawned()
            if launched is not None:
                launched()
            await run.ready()

        try:
            await asyncio.wait_for(started(), self.startup_timeout_seconds)
        except asyncio.TimeoutError:
            raise ReplicaStartFailed(f"{self.model_id!r} did not become ready within "
                                     f"{self.startup_timeout_seconds:.0f}s") from None

    async def unload(self, reason: str) -> None:
        """End its run; returns once nothing of it is left."""
        if self._run is not None:
            self._run, self._last = None, self._run
        self._device = None
        self.retiring = False
        if self._last is not None:
            await self._last.end(reason)

    def touch(self) -> None:
        """A request it serves began or ended: the idle clock restarts from now."""
        self._last_used = time.monotonic()

    def answered(self, reached: bool) -> None:
        """A request to this run's node proxy reached it, or could not connect (counted toward
        losing the node); nothing for a run on this machine."""
        door = self._run.target if self._run is not None else None
        if door is None:
            return
        if reached:
            door.reached()
        else:
            door.unreachable()

    def finish_stream(self) -> None:
        """A streamed reply of its has ended: no longer in flight, and the idle clock restarts
        from now."""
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


class CurrentRun:
    """One run of ``replica`` (its generation now), as the prompt keyer asks it (an ``Engine``):
    a tokenize sent once that run has ended or retired (a deferred fallback or shadow check) is
    refused, never sent to the replica's next run or to a port another listener may own by now."""

    def __init__(self, replica: Replica) -> None:
        self._replica, self._generation = replica, replica.generation

    @property
    def replica_id(self) -> str:
        return self._replica.replica_id

    async def send(self, method: str, path: str, body: bytes, headers: dict) -> httpx.Response:
        """One small request of the coordinator's own (a prompt's tokens), read whole, while this
        run is still its ready one.

        Raises:
            httpx.ConnectError: the run is over (or retiring): nothing was sent.
        """
        replica = self._replica
        if replica.generation != self._generation or not replica.running or replica.retiring:
            raise httpx.ConnectError(f"{replica.replica_id}'s run {self._generation} is over")
        replica.touch()
        target = replica.target
        try:
            response = await target.client.request(method, target.base_url + path, content=body,
                                                   headers={**headers, **target.headers})
        except (httpx.ConnectError, httpx.ConnectTimeout):
            replica.answered(reached=False)
            raise
        replica.answered(reached=True)
        return response
