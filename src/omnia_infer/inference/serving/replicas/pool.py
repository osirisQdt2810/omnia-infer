"""``WorkerPool``: 1..N replicas of one model in one mode; dispatches to one of them.

A replica starts when a request needs it, on the seat :class:`~omnia_infer.inference.serving.
scheduling.placement.Placement` finds; every request arriving while it starts waits for that
one start, never placing it again.

A request goes to the running replica with the least load, as the gateway counts it (D11):
requests in flight, waiting for a slot, and streams still being relayed. A pool that may run
more than one replica is given a :class:`~omnia_infer.inference.serving.routing.Router`
instead, which chooses among them by its filters, scorers and picker (§6.2) and may refuse a
saturated pool (``Saturated``); the scale-out below is counted before it routes. Scale-out (off by
default: ``max_replicas = 1``): once even the least-loaded replica has stayed full (its load at
the engine's sequence limit) for :attr:`WorkerPool.scale_out_after_seconds`, another replica
starts in the BACKGROUND on the seat ``spare()`` finds (a free GPU, never by unloading
anything); the request that noticed it is never held for that start, and a start that fails is
only logged.

While placement hands its device to a waiting load the pool DRAINS: what is in flight (or
already queued for a slot) finishes, a new request waits at the door, and once the replica is
unloaded the door opens and that request starts it again like any other cold one. A spare still
waiting for its seat is given up when the pool starts draining: it holds nothing yet, and it
would wait for placement's turn, which the load the pool drains for holds until the pool is
idle.

With agent processes (``serve --agents per-gpu``) a replica can also end because its agent was
lost. The pool then starts it again at once (:meth:`WorkerPool.revive`, on the coordinator's
word), and with ``resend_unsent`` a request that had not reached an engine is sent again rather
than failed, until ``load_wait_seconds``: one whose replica was lost while it waited for a slot
or for its start, or whose connection to the engine was refused. Never one whose request had
begun to be sent. A desktop's pools never resend.

Holds: ``PendingRegistration``, ``WorkerPool``.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import math
import time
from typing import TYPE_CHECKING, Awaitable, Callable, ClassVar, Optional

import httpx

from omnia_infer.core.process.loopback_port import LoopbackPort
from omnia_infer.inference.agents import AgentLost, NotForwarded
from omnia_infer.inference.serving.metrics import RefMeter
from omnia_infer.inference.serving.replicas.request_queue import LoadTimeout, RequestQueue
from omnia_infer.inference.serving.replicas.worker import Worker
from omnia_infer.inference.serving.routing import Candidate, RouteRequest

if TYPE_CHECKING:
    from pathlib import Path

    from omnia_infer.client.schemas.values import ModelRef
    from omnia_infer.devices import Device
    from omnia_infer.inference.engines.launch import WorkerLaunch
    from omnia_infer.inference.serving.routing import Router
    from omnia_infer.inference.serving.scheduling.placement import Seat

_LOG = logging.getLogger(__name__)
#: What finds a replica a seat: placement's own ``place()``, or ``place_spare()``.
Place = Callable[[], Awaitable["Seat"]]
#: A request's connection to its engine failed before a byte reached it, or its node's proxy
#: says nothing reached the engine: safe to send again.
_NOT_SENT = (httpx.ConnectError, httpx.ConnectTimeout, NotForwarded)


class _Unsent(Exception):
    """A request that never reached an engine, and why: it may be sent again."""


@dataclasses.dataclass(frozen=True)
class PendingRegistration:
    """A built :class:`WorkerPool`, ready for :meth:`~omnia_infer.inference.serving.model_manager.
    ModelManager.register`: what a
    :class:`~omnia_infer.server.services.pool_factory.WorkerPoolFactory` (a catalog model's
    factory, or a hand config's) hands back, so the caller never has to know how either was
    built."""

    ref: "ModelRef"
    kind: str
    pool: "WorkerPool"
    probe_name: str
    #: Which engine this pool launches through (``EngineService.remove_env()``'s own check, D7: an
    #: env a live pool still needs must never be deleted, catalog-tracked or not).
    engine_name: str


class WorkerPool:
    #: Seconds a request may wait for its replica to load, door included.
    load_wait_seconds: float = 300.0
    #: Seconds every running replica must stay full before another one starts.
    scale_out_after_seconds: float = 10.0
    #: The pause before a request that was not sent is sent again.
    resend_pause_seconds: ClassVar[float] = 0.1

    def __init__(self, model_id: str, required_mib: int, logs_dir: "Path", *,
                launch_factory: Callable[[int, "Device", float], "WorkerLaunch"],
                max_concurrency: int = 1, max_replicas: int = 1,
                offloadable: bool = False, router: Optional["Router"] = None,
                resend_unsent: bool = False) -> None:
        """``offloadable``: its engine can keep part of the weights in system RAM, so placement
        may seat it on a GPU a little too small for all of them. ``router``: how a request
        chooses among its running replicas (None: the least loaded, ties to the first).
        ``resend_unsent``: send a request again when it never reached an engine (agent
        processes only; see the module's docstring)."""
        self.model_id = model_id
        self.required_mib = required_mib
        self._logs_dir = logs_dir
        self._launch_factory = launch_factory
        self.max_concurrency = max_concurrency
        self.max_replicas = max_replicas
        self.offloadable = offloadable
        self.router = router
        self.resend_unsent = resend_unsent
        self._workers: list[Worker] = []
        self._queues: list[RequestQueue] = []
        self._listeners: list[Callable[[], None]] = []
        self._door = asyncio.Event()
        self._door.set()
        #: Since when even the least-loaded replica has been full; None while one has room.
        self._saturated_since: Optional[float] = None
        #: The last spare begun, and its start (:meth:`_scale_out`).
        self._spare: Optional[tuple[Worker, "asyncio.Future[None]"]] = None
        #: What its waits and its replicas' loads are recorded into (``ModelManager.register``
        #: sets its own before the first replica starts).
        self.meter = RefMeter.detached(model_id)

    @property
    def workers(self) -> list[Worker]:
        return list(self._workers)

    def in_flight(self) -> int:
        return sum(q.in_flight for q in self._queues)

    def waiting(self) -> int:
        """Requests waiting: for a slot, for a replica's start, or at the door while it
        drains."""
        return sum(q.waiting + q.awaiting_start + q.held for q in self._queues)

    def running(self) -> bool:
        return any(w.running for w in self._workers)

    def busy(self) -> int:
        """What keeps it from being unloaded to make room: requests in flight (a streamed reply
        until its last chunk), requests queued for a slot or waiting for its start, and a
        replica still starting. Requests held at a draining pool's door are not among them."""
        return (sum(q.in_flight + q.waiting + q.awaiting_start for q in self._queues)
                + sum(w.streams for w in self._workers)
                + sum(1 for w in self._workers if w.starting))

    def on_device_mib(self, worker: Worker) -> int:
        """What ``worker`` holds of its device: what its launch says it holds (vLLM's share of
        the card), else the need, less the share it offloads."""
        launch = worker.launch_spec
        if launch is not None and launch.device_mib:
            return launch.device_mib
        return math.ceil(self.required_mib * (1.0 - worker.offload))

    # --- the change signal and the door -----------------------------------------------------------
    def watch(self, listener: Callable[[], None]) -> None:
        """Call ``listener()`` whenever it may have become idle or unloaded (a request ended, a
        stream ended, a replica stopped): a load waiting for room looks again."""
        self._listeners.append(listener)

    def _changed(self) -> None:
        for listener in self._listeners:
            listener()

    @property
    def draining(self) -> bool:
        return not self._door.is_set()

    def drain(self) -> None:
        """Hold every new request at the door: what is in flight or queued finishes, nothing
        new starts on it (it is about to give its device to a waiting load), and a spare still
        waiting for its seat is given up."""
        self._door.clear()
        if self._spare is not None:
            worker, start = self._spare
            if not start.done() and not worker.running:
                start.cancel()

    def undrain(self) -> None:
        """Open the door again: the requests held there go on (starting it again if it was
        unloaded meanwhile)."""
        self._door.set()

    # --- traffic ---------------------------------------------------------------------------------
    def _new_replica(self) -> tuple[Worker, RequestQueue]:
        port = LoopbackPort.any_free()
        worker = Worker(self.model_id, self._launch_factory, port, self._logs_dir,
                        meter=self.meter)
        worker.on_release = self._changed
        queue = RequestQueue(max_concurrency=self.max_concurrency)
        self._workers.append(worker)
        self._queues.append(queue)
        return worker, queue

    def _load(self, worker: Worker, queue: RequestQueue) -> int:
        """One replica's load as the gateway counts it: requests in flight, waiting for a slot,
        and streams still being relayed."""
        return queue.in_flight + queue.waiting + worker.streams

    async def pick(self, place: Place, spare: Optional[Place] = None,
                   request: Optional[RouteRequest] = None) -> tuple[Worker, RequestQueue]:
        """The replica a request should use: a running one (the least loaded, ties to the
        first; or the one its :attr:`router` chooses for ``request``), else the one starting,
        waiting (within :attr:`load_wait_seconds`) for it: the first request to find the pool
        stopped begins the start, every later one waits for that same start.

        ``place`` is asked only when a replica is to START: a running one keeps its device
        whatever has happened on it since (another user starting there included). ``spare``
        (None: no scale-out) seats another replica in the background, once the replicas have
        stayed full (:meth:`_scale_out`).

        Raises:
            QueueFull: the room it would wait in (for a start, or at a draining pool's door)
                is full.
            LoadTimeout: it did not start within :attr:`load_wait_seconds`.
            Saturated: its router refuses a saturated pool (``[routing] saturation =
                "enforce"``).
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.load_wait_seconds
        if self.draining and self._queues:
            began = time.perf_counter()
            await self._queues[0].wait_for_start(self._door.wait(), self.load_wait_seconds,
                                                 held=True)
            self.meter.waited("door", time.perf_counter() - began)
        pairs = list(zip(self._workers, self._queues, strict=True))
        running = [(w, q) for w, q in pairs if w.running and not w.starting]
        if running:
            # The least-loaded one still queues it once all are full (RequestQueue's own
            # bounded waiting room answers queue_full once that is full too).
            loads = [self._load(*pair) for pair in running]
            if min(loads) >= self.max_concurrency:
                self._scale_out(spare)
            else:
                self._saturated_since = None
            if self.router is None:
                return running[loads.index(min(loads))]
            candidates = [Candidate(self._key(w), load, q.waiting, self.max_concurrency,
                                    queue_full=q.full)
                          for (w, q), load in zip(running, loads, strict=True)]
            key = self.router.route(request or RouteRequest(), candidates, self.meter)
            return next(pair for pair in running if self._key(pair[0]) == key)
        worker, queue = (next((p for p in pairs if p[0].starting), None)
                         or next((p for p in pairs if not p[0].running), None)
                         or self._new_replica())
        if not worker.starting:
            worker.begin(place, self.load_wait_seconds)
        began = time.perf_counter()
        await queue.wait_for_start(worker.started(), deadline - loop.time())
        self.meter.waited("load", time.perf_counter() - began)
        return worker, queue

    @staticmethod
    def _key(worker: Worker) -> str:
        """One run of ``worker``, as the router remembers it: a restarted replica inherits
        nothing."""
        return f"{worker.replica_id}/{worker.generation}"

    def _scale_out(self, spare: Optional[Place]) -> None:
        """Every running replica is full: once that has lasted :attr:`scale_out_after_seconds`,
        start one more on ``spare()``'s seat, in the background. Nothing while it drains, nor
        with as many replicas running or starting as :attr:`max_replicas` allows: then the
        window closes too, so a replica that goes later (evicted by placement) is replaced only
        after a whole window of its own."""
        if (spare is None or self.draining
                or sum(1 for w in self._workers if w.running or w.starting) >= self.max_replicas):
            self._saturated_since = None
            return
        now = time.monotonic()
        if self._saturated_since is None:
            self._saturated_since = now
            return
        if now - self._saturated_since < self.scale_out_after_seconds:
            return
        self._saturated_since = None
        pair = self._spare_replica()
        if pair is not None:
            start = pair[0].begin(spare, self.load_wait_seconds)
            start.add_done_callback(self._spare_ended)
            self._spare = (pair[0], start)

    def _spare_replica(self) -> Optional[tuple[Worker, RequestQueue]]:
        """A stopped replica to start again, else a new one while under :attr:`max_replicas`."""
        for worker, queue in zip(self._workers, self._queues, strict=True):
            if not worker.running and not worker.starting:
                return worker, queue
        return self._new_replica() if len(self._workers) < self.max_replicas else None

    def _spare_ended(self, start: "asyncio.Future[None]") -> None:
        """A spare's start ended; a failure is only logged (no request waits for it). Either
        way the pool may be idle now: a load waiting for it looks again."""
        error = None if start.cancelled() else start.exception()
        if error is not None:
            _LOG.info("[%s] no second replica: %s", self.model_id, error)
        self._changed()

    async def forward(self, place: Place, method: str, path: str, body: bytes, headers: dict,
                      *, spare: Optional[Place] = None) -> tuple:
        """One request: admitted through the replica's queue and forwarded. Its router (if
        any) reads it only when a replica runs: a cold start is never routed.

        Returns ``(response, worker)`` — the caller tells ``worker`` once a streamed reply
        ends (:class:`~omnia_infer.server.api.routes.openai.stream_relay.StreamRelay`), so it
        counts in flight, and the idle clock restarts, only when the stream really finished.
        With :attr:`resend_unsent`, a request that never reached an engine is sent again until
        :attr:`load_wait_seconds` (then ``LoadTimeout``).

        Raises:
            QueueFull: every running replica's waiting room is full, or its wait for a slot
                timed out.
            LoadTimeout: it did not start, or could not take the request, in time.
            Saturated: its router refuses a saturated pool (``[routing] saturation =
                "enforce"``).
        """
        try:
            request = (self.router.read(body, headers)
                       if self.router is not None and self.running() else None)
            if not self.resend_unsent:
                return await self._attempt(place, spare, request, method, path, body, headers)
            return await self._resending(place, spare, request, method, path, body, headers)
        finally:
            self._changed()

    async def _attempt(self, place: Place, spare: Optional[Place],
                       request: Optional[RouteRequest], method: str, path: str, body: bytes,
                       headers: dict) -> tuple:
        """One try: pick a replica, take a slot, send. With :attr:`resend_unsent`, a try that
        never reached an engine raises ``_Unsent``."""
        try:
            worker, queue = await self.pick(place, spare, request)
        except AgentLost as exc:
            if self.resend_unsent:
                raise _Unsent(str(exc)) from exc
            raise
        began = time.perf_counter()
        async with queue.admit():
            self.meter.waited("slot", time.perf_counter() - began)
            if self.resend_unsent and not worker.running:
                raise _Unsent(f"{worker.replica_id} ended while the request waited")
            try:
                response = await worker.send(method, path, body, headers)
            except _NOT_SENT as exc:
                if self.resend_unsent:
                    raise _Unsent(f"{worker.replica_id} refused it: {exc!r}") from exc
                raise
        return response, worker

    async def _resending(self, place: Place, spare: Optional[Place],
                         request: Optional[RouteRequest], method: str, path: str, body: bytes,
                         headers: dict) -> tuple:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.load_wait_seconds
        while True:
            try:
                return await self._attempt(place, spare, request, method, path, body, headers)
            except _Unsent as exc:
                if loop.time() + self.resend_pause_seconds >= deadline:
                    raise LoadTimeout(f"{self.model_id!r} could not take the request within "
                                      f"{self.load_wait_seconds:.0f}s: {exc}") from exc
                _LOG.info("[%s] a request that was not sent is sent again: %s",
                          self.model_id, exc)
                await asyncio.sleep(self.resend_pause_seconds)

    # --- replicas whose agent was lost -----------------------------------------------------------
    def revive(self, place: Place, spare: Optional[Place] = None) -> int:
        """Start again, in the background, every replica whose run ended by itself (its agent
        was lost, or it crashed) and is not starting already: the first on ``place`` when no
        other replica runs, any other on ``spare`` (skipped without one). Nothing while the
        pool drains. Returns how many starts were begun."""
        if self.draining:
            return 0
        begun = 0
        for worker in self._workers:
            if not worker.ended or worker.starting:
                continue
            others = any(w.running for w in self._workers if w is not worker)
            seat = spare if others or begun else place
            if seat is None:
                continue
            _LOG.info("[%s] %s ended; starting it again", self.model_id, worker.replica_id)
            worker.begin(seat, self.load_wait_seconds).add_done_callback(self._revived)
            begun += 1
        return begun

    def _revived(self, start: "asyncio.Future[None]") -> None:
        """A revived start ended; a failure is only logged (the requests waiting for it see it
        themselves). Either way a load waiting for room looks again."""
        error = None if start.cancelled() else start.exception()
        if error is not None:
            _LOG.info("[%s] not started again: %s", self.model_id, error)
        self._changed()

    def status(self) -> dict:
        """The model, its replicas (each with its load, ``in_flight``) and its requests in
        flight."""
        replicas = [{**w.status(), "in_flight": self._load(w, q)}
                    for w, q in zip(self._workers, self._queues, strict=True)]
        return {"model": self.model_id, "replicas": replicas, "in_flight": self.in_flight()}

    async def stop_all(self, reason: str) -> bool:
        stopped = any(w.running for w in self._workers)
        for worker in self._workers:
            await worker.unload(reason)
        self._changed()
        return stopped

    async def stop_if_idle(self, timeout_seconds: float) -> bool:
        """Unload each replica idle past ``timeout_seconds``; never one with a request still in
        flight, queued, or streaming."""
        if self.busy():
            return False
        stopped = False
        for worker in self._workers:
            if await worker.stop_if_idle(timeout_seconds):
                stopped = True
        if stopped:
            self._changed()
        return stopped

