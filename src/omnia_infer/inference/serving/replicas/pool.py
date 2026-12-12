"""``WorkerPool``: 1..N replicas of one model in one mode; dispatches to one of them.

A replica starts when a request needs it, on the seat :class:`~omnia_infer.inference.serving.
scheduling.placement.Placement` finds; every request arriving while it starts waits for that
one start, never placing it again.

A request goes to the replica its :class:`~omnia_infer.inference.serving.routing.RouteChooser`
chooses over the pool's route-table row (D20), read through :attr:`WorkerPool.route_source`
(the coordinator's own table, built live from this pool; its own row while unregistered), with
the gateway's own counts (D11): requests in flight, waiting for a slot, and streams still being
relayed. With no routing profile (a pool of one replica) that is the least loaded, ties to the
first; a pool that may run more than one replica has ``routing`` settings, and its profile's
filters, scorers and picker choose (§6.2) and may refuse a saturated pool (``Saturated``); the
scale-out below is counted before it chooses. The pool builds its row and chooses over it.
Scale-out (off by default: ``max_replicas = 1``): once even the least-loaded replica has
stayed full (its load at the engine's sequence limit) for
:attr:`WorkerPool.scale_out_after_seconds`, another replica starts in the BACKGROUND on the
seat ``spare()`` finds (a free GPU, never by unloading anything); the request that noticed it
is never held for that start, and a start that fails is only logged.

While placement hands its device to a waiting load the pool DRAINS: what is in flight (or
already queued for a slot) finishes, a new request waits at the door, and once the replica is
unloaded the door opens and that request starts it again like any other cold one. A spare still
waiting for its seat is given up when the pool starts draining: it holds nothing yet, and it
would wait for placement's turn, which the load the pool drains for holds until it is idle.

With agent processes (``serve --agents per-gpu``) a replica can also end because its agent was
lost. The pool then starts it again at once (:meth:`WorkerPool.revive`, on the coordinator's
word), and with ``resend_unsent`` a request that had not reached an engine is sent again rather
than failed, until ``load_wait_seconds``: one whose replica was lost while it waited for a slot
or for its start, or whose connection to the engine was refused. Never one whose request had
begun to be sent. A desktop's pools never resend.

With ``fair_queues`` (tenancy, ``[tenants]``: D23) every replica's waiting room orders requests
across tenants, each request's :class:`~omnia_infer.inference.serving.replicas.fairness.Flow`
passed down from :meth:`WorkerPool.forward`; the router sets aside a room that is full for that
request (``RequestQueue.full_for``), so D17 holds per request; and a streamed reply keeps its
slot until the stream ends, so the engine never holds more streams than the pool admits.

Where its replicas' engines stream their KV events (vLLM, D25), a request with a full chunk of
prompt is first keyed (:meth:`WorkerPool.keyed`: this process's tokenizer lanes, D31, else the
least-loaded replica's engine, D26), so the router reads the engines' index; the predicted
cached tokens are noted on the request's context for the reply's reported ones.

A request is admitted in one step, :meth:`WorkerPool.admitted` (the replica chosen, a slot
taken: an :class:`Admission`), and sent in another: ``forward`` does both in this process, and a
gateway worker process (0.18) is admitted here by the coordinator's broker and sends itself.

Holds: ``Unsent``, ``Admission``, ``WorkerPool``.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import logging
import math
import time
from typing import TYPE_CHECKING, AsyncIterator, Awaitable, Callable, ClassVar, Mapping, Optional

import httpx

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.core.process.loopback_port import LoopbackPort
from omnia_infer.core.telemetry import RequestContext
from omnia_infer.inference.agents import AgentLost, NotForwarded
from omnia_infer.inference.serving.metrics import RefMeter
from omnia_infer.inference.serving.prompts.engine import TokenizeCall
from omnia_infer.inference.serving.prompts.keyer import PromptKeyer
from omnia_infer.inference.serving.replicas.fairness import Flow
from omnia_infer.inference.serving.replicas.request_queue import LoadTimeout, RequestQueue, Slot
from omnia_infer.inference.serving.replicas.worker import Worker
from omnia_infer.inference.serving.routing.chooser import ReplicaCount, RouteChooser
from omnia_infer.inference.serving.routing.request import RouteRequest
from omnia_infer.inference.serving.routing.table.routes import (
    AdmissionLimits,
    ModelRoutes,
    ReplicaGauges,
    RouteProfile,
    RouteReplica,
    RouteState,
)

if TYPE_CHECKING:
    from pathlib import Path

    from omnia_infer.core.home.tables import RoutingSettings
    from omnia_infer.devices import Device
    from omnia_infer.inference.engines.gauges import EngineLoad
    from omnia_infer.inference.engines.launch import WorkerLaunch
    from omnia_infer.inference.serving.routing.table.source import RouteTableSource
    from omnia_infer.inference.serving.scheduling.placement import Seat

_LOG = logging.getLogger(__name__)
#: What finds a replica a seat: placement's own ``place()``, or ``place_spare()``.
Place = Callable[[], Awaitable["Seat"]]
#: A request's connection to its engine failed before a byte reached it, or its node's proxy
#: says nothing reached the engine: safe to send again.
_NOT_SENT = (httpx.ConnectError, httpx.ConnectTimeout, NotForwarded)


class Unsent(Exception):
    """A request that never reached an engine, and why: it may be sent again."""


@dataclasses.dataclass(frozen=True)
class Admission:
    """One request admitted to a replica: the replica, its room, the slot it holds there (a
    fair room's; None in a FIFO one), the cached tokens the route predicted (a precise route;
    else None), whether a try that never reaches the engine may be sent again, and the
    replica's run as the router keys it (``<replica id>/<generation>``)."""

    worker: Worker
    queue: RequestQueue
    slot: Optional[Slot]
    predicted: Optional[int]
    resend_unsent: bool = False
    key: str = ""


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
                offloadable: bool = False, routing: Optional["RoutingSettings"] = None,
                resend_unsent: bool = False, fair_queues: bool = False) -> None:
        """``offloadable``: its engine can keep part of the weights in system RAM, so placement
        may seat it on a GPU a little too small for all of them. ``routing``: its routing
        profile, how a request chooses among its running replicas (None: the least loaded,
        ties to the first, and the body is never read).
        ``resend_unsent``: send a request again when it never reached an engine (agent
        processes only; see the module's docstring). ``fair_queues``: its replicas' waiting
        rooms order requests across tenants (tenancy only)."""
        self.model_id = model_id
        self.required_mib = required_mib
        self._logs_dir = logs_dir
        self._launch_factory = launch_factory
        self.max_concurrency = max_concurrency
        self.max_replicas = max_replicas
        self.offloadable = offloadable
        self.routing = routing
        self._profile = RouteProfile.of(routing) if routing is not None else None
        #: Its model and mode, and where it reads its row (``ModelManager.register`` sets
        #: both; while None it reads its own row).
        self.ref: Optional[ModelRef] = None
        self.route_source: Optional["RouteTableSource"] = None
        self.chooser = RouteChooser(model=model_id)
        #: How a prompt is keyed (D31; None: the engine's ``/tokenize`` alone, 0.18's).
        self.prompts: Optional[PromptKeyer] = None
        self.resend_unsent = resend_unsent
        self.fair_queues = fair_queues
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

    def changed(self) -> None:
        """Tell every listener it may have become idle (a request or a stream ended)."""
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
        queue = RequestQueue(max_concurrency=self.max_concurrency, fair=self.fair_queues)
        worker.on_release = self._stream_ended(queue)
        self._workers.append(worker)
        self._queues.append(queue)
        return worker, queue

    def _stream_ended(self, queue: RequestQueue) -> Callable[[], None]:
        """What a replica's stream ending does: frees the slot it kept in a fair room (nothing
        in a FIFO one), then tells the pool it may be idle."""

        def ended() -> None:
            queue.end_stream()
            self.changed()

        return ended

    def _load(self, worker: Worker, queue: RequestQueue) -> int:
        """One replica's load as the gateway counts it: requests in flight, waiting for a slot,
        and streams still being relayed."""
        return queue.in_flight + queue.waiting + worker.streams

    # --- the route table -------------------------------------------------------------------------
    def model_routes(self, ref: ModelRef, kind: str = "", engine: str = "", *,
                     loads: Optional[Mapping[str, "EngineLoad"]] = None) -> ModelRoutes:
        """Its row of the route table, built now: its replicas running or starting, in its own
        order (READY once started, STARTING while starting), each with its engine's last
        gauges from ``loads`` (by replica id) and its KV block size while its events stream,
        its profile and admission limits."""
        loads = loads or {}
        replicas = []
        for worker in self._workers:
            if not (worker.running or worker.starting):
                continue
            device = worker.device
            base_url, proxied = worker.address()
            load = loads.get(worker.replica_id)
            launch = getattr(worker, "launch_spec", None)  # a test's stand-in may have none
            kv = launch.kv_events if launch is not None else None
            replicas.append(RouteReplica(
                self._key(worker),
                RouteState.STARTING if worker.starting else RouteState.READY,
                device.node if device is not None else "",
                device.id if device is not None else "",
                device.backend if device is not None else "", base_url, proxied,
                ReplicaGauges(load.requests_running, load.requests_waiting, load.kv_usage)
                if load is not None else None,
                self.chooser.memory.kv.stream(self._key(worker)) or 0,
                kv.tokenize_path if kv is not None else ""))
        queue = self._queues[0] if self._queues else RequestQueue(self.max_concurrency)
        return ModelRoutes(ref.id, ref.mode.value, kind, engine, self.max_replicas,
                           self._profile,
                           AdmissionLimits(self.max_concurrency, queue.depth,
                                           queue.timeout_seconds, self.load_wait_seconds,
                                           self.fair_queues),
                           self.draining, tuple(replicas))

    def _routes(self) -> ModelRoutes:
        """Its row: the table's while registered; its own while not (or once the table has
        none: unregistered while requests wait at its door, which it still serves)."""
        routes = (self.route_source.routes(self.ref)
                  if self.route_source is not None and self.ref is not None else None)
        return routes if routes is not None else self.model_routes(
            self.ref or ModelRef(self.model_id, Mode.GPU))

    async def pick(self, place: Place, spare: Optional[Place] = None,
                   request: Optional[RouteRequest] = None,
                   flow: Optional[Flow] = None) -> tuple[Worker, RequestQueue]:
        """The replica a request should use: a running one (the one its :attr:`chooser`
        chooses for ``request`` over its row; with no profile the least loaded, ties to the
        first), else the one starting, waiting (within :attr:`load_wait_seconds`) for it: the
        first request to find the pool stopped begins the start, every later one waits.

        ``place`` is asked only when a replica is to START: a running one keeps its device
        whatever has happened on it since (another user starting there included). ``spare``
        (None: no scale-out) seats another replica in the background, once the replicas have
        stayed full (:meth:`_scale_out`). ``flow``: who it is for (tenancy), so a room full
        for it is set aside, and its waits take their fair place.

        Raises:
            QueueFull: the room it would wait in (a start, a draining pool's door) is full.
            LoadTimeout: it did not start within :attr:`load_wait_seconds`.
            Saturated: its profile refuses a saturated pool (``[routing] saturation =
                "enforce"``).
        """
        worker, queue, _predicted = await self._choose(place, spare, request, flow)
        return worker, queue

    async def _choose(self, place: Place, spare: Optional[Place],
                      request: Optional[RouteRequest],
                      flow: Optional[Flow]) -> tuple[Worker, RequestQueue, Optional[int]]:
        """:meth:`pick`, with the cached tokens its route predicted (None for none)."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.load_wait_seconds
        if self.draining and self._queues:
            began = time.perf_counter()
            await self._queues[0].wait_for_start(self._door.wait(), self.load_wait_seconds,
                                                 held=True, flow=flow)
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
            routes = self._routes()
            counts = {self._key(w): ReplicaCount(load, q.waiting, q.full_for(flow))
                      for (w, q), load in zip(running, loads, strict=True)}
            self.chooser.memory.kv.retain({self._key(w) for w in self._workers
                                           if w.running or w.starting})
            # It has waited at its door already: a drain begun since holds the next request.
            key = self.chooser.choose(dataclasses.replace(routes, draining=False), counts,
                                      request or RouteRequest(), self.meter)
            if key is not None:
                worker, queue = next(pair for pair in running if self._key(pair[0]) == key)
                return worker, queue, self._predicted(request)
        worker, queue = (next((p for p in pairs if p[0].starting), None)
                         or next((p for p in pairs if not p[0].running), None)
                         or self._new_replica())
        if not worker.starting:
            worker.begin(place, self.load_wait_seconds)
        began = time.perf_counter()
        await queue.wait_for_start(worker.started(), deadline - loop.time(), flow=flow)
        self.meter.waited("load", time.perf_counter() - began)
        return worker, queue, None

    def _predicted(self, request: Optional[RouteRequest]) -> Optional[int]:
        """The cached tokens the route just predicted for ``request`` (a precise route: its
        prompt has block keys); None for any other."""
        router = self.chooser.router
        if request is None or not request.blocks or router is None:
            return None
        return router.last_predicted_tokens

    @staticmethod
    def _note_prefix(admission: Admission, request: Optional[RouteRequest]) -> None:
        """The request's predicted cached tokens beside its prompt's (a precise route), for
        the reply's reported ones."""
        context = RequestContext.current()
        if context is not None and request is not None and admission.predicted is not None:
            context.note_prefix(admission.predicted, request.prompt_tokens)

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
        self.changed()

    async def forward(self, place: Place, method: str, path: str, body: bytes, headers: dict,
                      *, spare: Optional[Place] = None, flow: Optional[Flow] = None) -> tuple:
        """One request: admitted through the replica's queue and forwarded. Its body is read
        only when its row has a routing profile and a replica runs: a cold start is never
        routed.

        Returns ``(response, worker)`` — the caller tells ``worker`` once a streamed reply
        ends (:class:`~omnia_infer.server.api.routes.openai.stream_relay.StreamRelay`), so it
        counts in flight, and the idle clock restarts, only when the stream really finished.
        With :attr:`resend_unsent`, a request that never reached an engine is sent again until
        :attr:`load_wait_seconds` (then ``LoadTimeout``). ``flow``: who it is for (tenancy).

        Raises:
            QueueFull: every running replica's waiting room is full, or its wait for a slot
                timed out (``Displaced``: its place went to another tenant's request).
            LoadTimeout: it did not start, or could not take the request, in time.
            Saturated: its profile refuses a saturated pool (``[routing] saturation =
                "enforce"``).
        """
        try:
            routes = self._routes()
            request = await self.keyed(
                self.chooser.read(body, headers)
                if RouteChooser.reads_body(routes) and self.running() else None, path, body)
            if not self.resend_unsent:
                return await self._attempt(place, spare, request, method, path, body, headers,
                                           flow)
            return await self._resending(place, spare, request, method, path, body, headers,
                                         flow)
        finally:
            self.changed()

    async def keyed(self, request: Optional[RouteRequest], path: str,
                    body: bytes) -> Optional[RouteRequest]:
        """``request`` with its block keys (D25) through :attr:`prompts`, while its running
        replicas' KV streams agree on a block size and it has a full chunk (or token ids); else
        as it was. ``forward`` and the broker (a gateway worker's ``Admit``) key here."""
        if request is None or not self.chooser.memory.kv.any_live() or not (
                request.chunks or TokenizeCall.given_tokens(path, body) is not None):
            return request
        pairs = [(w, q) for w, q in zip(self._workers, self._queues, strict=True)
                 if w.running and not w.starting and w.launch_spec is not None
                 and w.launch_spec.kv_events is not None
                 and w.launch_spec.kv_events.tokenize_path]
        size = self.chooser.memory.kv.block_tokens([self._key(w) for w, _q in pairs])
        if not pairs or size is None:
            return request
        worker, _queue = min(pairs, key=lambda pair: self._load(*pair))
        if self.prompts is None:
            self.prompts = PromptKeyer.engine_only(self.model_id)
        return await self.prompts.keyed(request, path, body, engine=worker,
                                        source=worker.launch_spec.kv_events,
                                        block_tokens=size, meter=self.meter)

    @contextlib.asynccontextmanager
    async def admitted(self, place: Place, spare: Optional[Place],
                       request: Optional[RouteRequest],
                       flow: Optional[Flow] = None) -> AsyncIterator[Admission]:
        """One request admitted: its replica chosen (:meth:`pick`) and a slot taken in its
        room, held while the context lasts. With :attr:`resend_unsent`, a replica lost before
        the request could be sent raises :class:`Unsent` (it may be sent again).

        Raises:
            QueueFull, Displaced, LoadTimeout, Saturated: as :meth:`forward`.
            Unsent: (``resend_unsent``) its agent was lost, or its replica ended while it
                waited.
        """
        try:
            worker, queue, predicted = await self._choose(place, spare, request, flow)
        except AgentLost as exc:
            if self.resend_unsent:
                raise Unsent(str(exc)) from exc
            raise
        began = time.perf_counter()
        async with queue.admit(flow) as slot:
            self.meter.waited("slot", time.perf_counter() - began)
            if self.resend_unsent and not worker.running:
                raise Unsent(f"{worker.replica_id} ended while the request waited")
            yield Admission(worker, queue, slot, predicted, self.resend_unsent,
                            self._key(worker))

    async def _attempt(self, place: Place, spare: Optional[Place],
                       request: Optional[RouteRequest], method: str, path: str, body: bytes,
                       headers: dict, flow: Optional[Flow] = None) -> tuple:
        """One try: admitted (:meth:`admitted`), then sent. With :attr:`resend_unsent`, a try
        that never reached an engine raises ``Unsent``."""
        async with self.admitted(place, spare, request, flow) as admission:
            self._note_prefix(admission, request)
            worker = admission.worker
            try:
                response = await worker.send(method, path, body, headers)
            except _NOT_SENT as exc:
                if self.resend_unsent:
                    raise Unsent(f"{worker.replica_id} refused it: {exc!r}") from exc
                raise
            if admission.slot is not None and "text/event-stream" in getattr(
                    response, "headers", {}).get("content-type", ""):
                admission.slot.keep()  # a fair room: the stream holds the slot until it ends
        return response, worker

    async def _resending(self, place: Place, spare: Optional[Place],
                         request: Optional[RouteRequest], method: str, path: str, body: bytes,
                         headers: dict, flow: Optional[Flow] = None) -> tuple:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.load_wait_seconds
        while True:
            try:
                return await self._attempt(place, spare, request, method, path, body, headers,
                                           flow)
            except Unsent as exc:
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
        self.changed()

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
        self.changed()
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
            self.changed()
        return stopped

