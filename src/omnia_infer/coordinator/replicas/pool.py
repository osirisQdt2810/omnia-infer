"""``ReplicaPool``: 1..N replicas of one model in one mode; dispatches to one of them.

A replica starts when a request needs it, on the seat ``Placement`` finds; every request
arriving while it starts waits for that one start. A request goes to the replica its
``RouteChooser`` chooses over the pool's route-table row (D20, read through
:attr:`ReplicaPool.route_source`), with the gateway's own counts (D11: in flight, waiting,
streams): the least loaded with no profile, else its filters, scorers and picker (§6.2), which
may refuse a saturated pool. Scale-out (``max_replicas`` above 1): once even the least-loaded
replica has stayed full for :attr:`ReplicaPool.scale_out_after_seconds`, another starts in the
background on the seat ``spare()`` finds (never by unloading anything).

While placement hands its device to a waiting load the pool DRAINS: what is in flight finishes,
a new request waits at the door, and once the replica is unloaded the door opens and that
request starts it again; a spare still waiting for its seat is given up.

With agent processes a replica can also end because its agent was lost: the pool starts it
again at once (:meth:`ReplicaPool.revive`), and with ``resend_unsent`` a request that had not
reached an engine (never one begun) is sent again until ``load_wait_seconds``. A replica whose
agent drains (1.0) retires (:meth:`ReplicaPool.retire`): listed DRAINING, never chosen, one more
started elsewhere, and unloaded once idle.

With ``fair_queues`` (tenancy, D23) every replica's room orders requests across tenants (each
request's ``Flow`` passed down from :meth:`ReplicaPool.forward`); the router sets aside a room
full for that request, so D17 holds per request; a streamed reply keeps its slot to its end.

Where its replicas' engines stream their KV events (vLLM, D25), a request with a full chunk of
prompt is first keyed (:meth:`ReplicaPool.keyed`: this process's tokenizer lanes, D31, else the
least-loaded replica's engine, D26), so the router reads the engines' index; the predicted
cached tokens are noted on the request's context for the reply's reported ones.

A request is admitted (:meth:`ReplicaPool.admitted`) and sent in two steps: ``forward`` does both;
a gateway worker process (0.18) is admitted here by the broker and sends itself.

Holds: ``Unsent``, ``Admission``, ``ReplicaPool``.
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
from omnia_infer.coordinator.metrics import RefMeter
from omnia_infer.coordinator.replicas.replica import CurrentRun, Replica
from omnia_infer.coordinator.replicas.request_queue import RequestQueue, Slot
from omnia_infer.core.contracts.admission.flow import Flow
from omnia_infer.core.contracts.admission.refusals import LoadTimeout
from omnia_infer.core.contracts.agent.node import AgentLost, NotForwarded
from omnia_infer.core.contracts.routing.routes import (
    AdmissionLimits,
    ModelRoutes,
    ReplicaGauges,
    RouteProfile,
    RouteReplica,
    RouteState,
)
from omnia_infer.core.telemetry import RequestContext
from omnia_infer.router.chooser import ReplicaCount, RouteChooser
from omnia_infer.router.prompts.engine import TokenizeCall
from omnia_infer.router.prompts.keyer import PromptKeyer
from omnia_infer.router.request import RouteRequest

if TYPE_CHECKING:
    from omnia_infer.coordinator.placement.placement import Seat
    from omnia_infer.core.contracts.engine.gauges import EngineLoad
    from omnia_infer.core.contracts.engine.launch import WorkerLaunch
    from omnia_infer.core.contracts.routing.source import RouteTableSource
    from omnia_infer.core.devices import Device
    from omnia_infer.core.home.tables import RoutingSettings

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

    replica: Replica
    queue: RequestQueue
    slot: Optional[Slot]
    predicted: Optional[int]
    resend_unsent: bool = False
    key: str = ""


class ReplicaPool:
    #: Seconds a request may wait for its replica to load, door included.
    load_wait_seconds: float = 300.0
    #: Seconds every running replica must stay full before another one starts.
    scale_out_after_seconds: float = 10.0
    #: The pause before a request that was not sent is sent again.
    resend_pause_seconds: ClassVar[float] = 0.1

    def __init__(self, model_id: str, required_mib: int, *,
                launch_factory: Callable[[int, "Device", float], "WorkerLaunch"],
                max_concurrency: int = 1, max_replicas: int = 1,
                offloadable: bool = False, routing: Optional["RoutingSettings"] = None,
                resend_unsent: bool = False, fair_queues: bool = False,
                keeps_connections: bool = True) -> None:
        """``offloadable``: part of its weights may stay in system RAM; ``routing``: its
        profile (None: the least loaded, the body never read); ``resend_unsent``: send again
        what never reached an engine (agents only); ``fair_queues``: fair rooms (tenancy);
        ``keeps_connections``: its engine's (``Engine``)."""
        self.model_id = model_id
        self.required_mib = required_mib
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
        self.keeps_connections = keeps_connections
        self._replicas: list[Replica] = []
        self._queues: list[RequestQueue] = []
        self._listeners: list[Callable[[], None]] = []
        self._door = asyncio.Event()
        self._door.set()
        #: Since when even the least-loaded replica has been full; None while one has room.
        self._saturated_since: Optional[float] = None
        #: The last spare begun, and its start (:meth:`_scale_out`).
        self._spare: Optional[tuple[Replica, "asyncio.Future[None]"]] = None
        #: Retired replicas being unloaded (:meth:`retire`), and the last stand-in begun.
        self._unloading: dict[Replica, "asyncio.Future[None]"] = {}
        self._stand_in: Optional["asyncio.Future[None]"] = None  # its start
        #: What its waits and its replicas' loads are recorded into (``ModelManager.register``
        #: sets its own before the first replica starts).
        self.meter = RefMeter.detached(model_id)

    @property
    def replicas(self) -> list[Replica]:
        return list(self._replicas)

    def in_flight(self) -> int:
        return sum(q.in_flight for q in self._queues)

    def waiting(self) -> int:
        """Requests waiting: for a slot, for a replica's start, or at the door while it drains."""
        return sum(q.waiting + q.awaiting_start + q.held for q in self._queues)

    def running(self) -> bool:
        return any(r.running for r in self._replicas)

    def busy(self) -> int:
        """What keeps it from being unloaded to make room: requests in flight (a stream until
        its last chunk), queued or waiting for a start, and a replica starting (not those held
        at a draining pool's door)."""
        return (sum(q.in_flight + q.waiting + q.awaiting_start for q in self._queues)
                + sum(r.streams for r in self._replicas)
                + sum(1 for r in self._replicas if r.starting))

    def on_device_mib(self, replica: Replica) -> int:
        """What ``replica`` holds of its device: what its launch says it holds (vLLM's share of
        the card), else the need, less the share it offloads."""
        launch = replica.launch_spec
        if launch is not None and launch.device_mib:
            return launch.device_mib
        return math.ceil(self.required_mib * (1.0 - replica.offload))

    # --- the change signal and the door -----------------------------------------------------------
    def watch(self, listener: Callable[[], None]) -> None:
        """Call ``listener()`` whenever it may have become idle or unloaded (a request ended, a
        stream ended, a replica stopped): a load waiting for room looks again."""
        self._listeners.append(listener)

    def changed(self) -> None:
        """Tell every listener it may have become idle."""
        for listener in self._listeners:
            listener()

    @property
    def draining(self) -> bool:
        return not self._door.is_set()

    def drain(self) -> None:
        """Hold every new request at the door (its device goes to a waiting load); a spare
        still waiting for its seat is given up."""
        self._door.clear()
        if self._spare is not None:
            replica, start = self._spare
            if not start.done() and not replica.running:
                start.cancel()

    def undrain(self) -> None:
        """Open the door again: the requests held there go on (starting it again if it was
        unloaded meanwhile)."""
        self._door.set()

    # --- traffic ---------------------------------------------------------------------------------
    def _new_replica(self) -> tuple[Replica, RequestQueue]:
        replica = Replica(self.model_id, self._launch_factory, self.meter,
                          keeps_connections=self.keeps_connections)
        queue = RequestQueue(max_concurrency=self.max_concurrency, fair=self.fair_queues)
        replica.on_release = self._stream_ended(queue)
        self._replicas.append(replica)
        self._queues.append(queue)
        return replica, queue

    def _stream_ended(self, queue: RequestQueue) -> Callable[[], None]:
        """A stream's end: the slot it kept in a fair room freed, the pool maybe idle."""

        def ended() -> None:
            queue.end_stream()
            self.changed()

        return ended

    def _load(self, replica: Replica, queue: RequestQueue) -> int:
        """One replica's load as the gateway counts it: in flight, waiting, streaming."""
        return queue.in_flight + queue.waiting + replica.streams

    # --- the route table -------------------------------------------------------------------------
    def model_routes(self, ref: ModelRef, kind: str = "", engine: str = "", *,
                     loads: Optional[Mapping[str, "EngineLoad"]] = None) -> ModelRoutes:
        """Its row of the route table, built now: its replicas running or starting, in order
        (READY, STARTING, or DRAINING retiring), each with its engine's last gauges from
        ``loads`` and its KV block size while its events stream; its profile and limits."""
        loads = loads or {}
        replicas = []
        for replica in self._replicas:
            if not (replica.running or replica.starting):
                continue
            device = replica.device
            base_url, proxied = replica.address()
            load = loads.get(replica.replica_id)
            launch = getattr(replica, "launch_spec", None)  # a test's stand-in may have none
            kv = launch.kv_events if launch is not None else None
            replicas.append(RouteReplica(
                self._key(replica),
                RouteState.STARTING if replica.starting else
                RouteState.DRAINING if replica.retiring else RouteState.READY,
                device.node if device is not None else "",
                device.id if device is not None else "",
                device.backend if device is not None else "", base_url, proxied,
                ReplicaGauges(load.requests_running, load.requests_waiting, load.kv_usage)
                if load is not None else None,
                self.chooser.memory.kv.stream(self._key(replica)) or 0,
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
                   flow: Optional[Flow] = None) -> tuple[Replica, RequestQueue]:
        """The replica a request should use: a running one (its :attr:`chooser`'s choice over
        its row), else the one starting, waited for (within :attr:`load_wait_seconds`): the
        first request to find the pool stopped begins the start. ``place`` is asked only when
        a replica is to START; ``spare`` (None: no scale-out) seats another in the background
        once the replicas have stayed full; ``flow``: who it is for (tenancy).

        Raises:
            QueueFull, LoadTimeout, Saturated: as :meth:`forward`.
        """
        replica, queue, _predicted = await self._choose(place, spare, request, flow)
        return replica, queue

    async def _choose(self, place: Place, spare: Optional[Place], request: Optional[RouteRequest],
                      flow: Optional[Flow], deadline: Optional[float] = None,
                      ) -> tuple[Replica, RequestQueue, Optional[int]]:
        """:meth:`pick`, with the cached tokens its route predicted (None for none)."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.load_wait_seconds if deadline is None else deadline
        if self.draining and self._queues:
            began = time.perf_counter()
            await self._queues[0].wait_for_start(self._door.wait(), self.load_wait_seconds,
                                                 held=True, flow=flow)
            self.meter.waited("door", time.perf_counter() - began)
        pairs = list(zip(self._replicas, self._queues, strict=True))
        running = [(r, q) for r, q in pairs if r.running and not r.starting and not r.retiring]
        if running:
            # The least-loaded one still queues it once all are full (RequestQueue's own
            # bounded waiting room answers queue_full once that is full too).
            loads = [self._load(*pair) for pair in running]
            if min(loads) >= self.max_concurrency:
                self._scale_out(spare)
            else:
                self._saturated_since = None
            routes = self._routes()
            counts = {self._key(r): ReplicaCount(load, q.waiting, q.full_for(flow))
                      for (r, q), load in zip(running, loads, strict=True)}
            self.chooser.memory.kv.retain({self._key(r) for r in self._replicas
                                           if r.running or r.starting})
            # It has waited at its door already: a drain begun since holds the next request.
            key = self.chooser.choose(dataclasses.replace(routes, draining=False), counts,
                                      request or RouteRequest(), self.meter)
            if key is not None:
                replica, queue = next(pair for pair in running if self._key(pair[0]) == key)
                return replica, queue, self._predicted(request)
        replica, queue = (next((p for p in pairs if p[0].starting and not p[0].retiring), None)
                         or next((p for p in pairs if not p[0].running), None)
                         or self._new_replica())
        start = replica.start if replica.starting else replica.begin(place, self.load_wait_seconds)
        began = time.perf_counter()
        try:
            await queue.wait_for_start(replica.started(), deadline - loop.time(), flow=flow)
        except Exception:
            if start is None or start is not self._stand_in or not start.done() \
                    or start.cancelled() or start.exception() is None or loop.time() >= deadline:
                raise  # else the stand-in found no seat: placed plainly (one start), in time
            return await self._choose(place, spare, request, flow, deadline)
        if replica.retiring and loop.time() < deadline:  # retired while it started: elsewhere
            return await self._choose(place, spare, request, flow, deadline)
        self.meter.waited("load", time.perf_counter() - began)
        return replica, queue, None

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
    def _key(replica: Replica) -> str:
        """One run of ``replica``, as the router remembers it: a restarted replica inherits
        nothing."""
        return f"{replica.replica_id}/{replica.generation}"

    def _scale_out(self, spare: Optional[Place]) -> None:
        """Every running replica is full: once that has lasted :attr:`scale_out_after_seconds`,
        start one more on ``spare()``'s seat, in the background; nothing while it drains or
        at :attr:`max_replicas` (the window closes then too)."""
        if (spare is None or self.draining
                or sum(1 for r in self._replicas if r.running or r.starting) >= self.max_replicas):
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

    def _spare_replica(self) -> Optional[tuple[Replica, RequestQueue]]:
        """A stopped replica to start again, else a new one while under :attr:`max_replicas`."""
        for replica, queue in zip(self._replicas, self._queues, strict=True):
            if not replica.running and not replica.starting:
                return replica, queue
        return self._new_replica() if len(self._replicas) < self.max_replicas else None

    def _spare_ended(self, start: "asyncio.Future[None]") -> None:
        """A spare's start ended (a failure only logged); a load waiting may look again."""
        error = None if start.cancelled() else start.exception()
        if error is not None:
            _LOG.info("[%s] no second replica: %s", self.model_id, error)
        self.changed()

    async def forward(self, place: Place, method: str, path: str, body: bytes, headers: dict,
                      *, spare: Optional[Place] = None, flow: Optional[Flow] = None) -> tuple:
        """One request: admitted through the replica's queue and forwarded (its body read only
        when its row has a profile and a replica runs). Returns ``(response, replica)``: the
        caller tells ``replica`` once a streamed reply ends. With :attr:`resend_unsent`, one
        that never reached an engine is sent again until :attr:`load_wait_seconds`.

        Raises:
            QueueFull: every room is full, or its wait for a slot timed out (``Displaced``).
            LoadTimeout: it did not start, or could not take the request, in time.
            Saturated: its profile refuses a saturated pool (``saturation = "enforce"``).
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
        pairs = [(r, q) for r, q in zip(self._replicas, self._queues, strict=True)
                 if r.running and not r.starting and not r.retiring and r.launch_spec is not None
                 and r.launch_spec.kv_events is not None
                 and r.launch_spec.kv_events.tokenize_path]
        size = self.chooser.memory.kv.block_tokens([self._key(r) for r, _q in pairs])
        if not pairs or size is None:
            return request
        replica, _queue = min(pairs, key=lambda pair: self._load(*pair))
        if self.prompts is None:
            self.prompts = PromptKeyer.engine_only(self.model_id)
        return await self.prompts.keyed(request, path, body, engine=CurrentRun(replica),
                                        source=replica.launch_spec.kv_events,
                                        block_tokens=size, meter=self.meter)

    @contextlib.asynccontextmanager
    async def admitted(self, place: Place, spare: Optional[Place],
                       request: Optional[RouteRequest],
                       flow: Optional[Flow] = None) -> AsyncIterator[Admission]:
        """One request admitted: its replica chosen (:meth:`pick`) and a slot taken in its
        room, held while the context lasts.

        Raises:
            QueueFull, Displaced, LoadTimeout, Saturated: as :meth:`forward`.
            Unsent: (``resend_unsent``) its agent was lost, or its replica ended while it
                waited.
        """
        try:
            replica, queue, predicted = await self._choose(place, spare, request, flow)
        except AgentLost as exc:
            if self.resend_unsent:
                raise Unsent(str(exc)) from exc
            raise
        began = time.perf_counter()
        async with queue.admit(flow) as slot:
            self.meter.waited("slot", time.perf_counter() - began)
            if self.resend_unsent and not replica.running:
                raise Unsent(f"{replica.replica_id} ended while the request waited")
            yield Admission(replica, queue, slot, predicted, self.resend_unsent,
                            self._key(replica))

    async def _attempt(self, place: Place, spare: Optional[Place],
                       request: Optional[RouteRequest], method: str, path: str, body: bytes,
                       headers: dict, flow: Optional[Flow] = None) -> tuple:
        """One try: admitted (:meth:`admitted`), then sent. With :attr:`resend_unsent`, a try
        that never reached an engine raises ``Unsent``."""
        async with self.admitted(place, spare, request, flow) as admission:
            self._note_prefix(admission, request)
            replica = admission.replica
            try:
                response = await replica.send(method, path, body, headers)
            except _NOT_SENT as exc:
                if self.resend_unsent:
                    raise Unsent(f"{replica.replica_id} refused it: {exc!r}") from exc
                raise
            if admission.slot is not None and "text/event-stream" in getattr(
                    response, "headers", {}).get("content-type", ""):
                admission.slot.keep()  # a fair room: the stream holds the slot until it ends
        return response, replica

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

    # --- replicas whose agent drains (1.0) ------------------------------------------------------
    def retire(self, devices: frozenset[str], spare: Optional[Place]) -> int:
        """Retire every replica on ``devices`` (a draining agent's): never chosen again, one
        more started on ``spare`` while fewer than :attr:`max_replicas` others run (best
        effort), each unloaded once its load is 0. How many were retired now."""
        pairs = list(zip(self._replicas, self._queues, strict=True))
        retired = 0
        for replica, _queue in pairs:
            device = replica.device
            if not replica.retiring and (replica.running or replica.starting) \
                    and device is not None and device.id in devices:
                replica.retiring, retired = True, retired + 1
                _LOG.info("[%s] %s retires: its agent drains", self.model_id, replica.replica_id)
        others = sum(1 for r in self._replicas if (r.running or r.starting) and not r.retiring)
        if retired and spare is not None and others < self.max_replicas:
            stand_in = next((r for r, _q in pairs if not r.running and not r.starting),
                            None) or self._new_replica()[0]
            self._stand_in = stand_in.begin(spare, self.load_wait_seconds)
            self._stand_in.add_done_callback(self._spare_ended)
        for replica, queue in pairs:
            if replica.retiring and replica.running and not replica.starting \
                    and replica not in self._unloading and not queue.awaiting_start \
                    and self._load(replica, queue) == 0:
                task = asyncio.ensure_future(replica.unload("its agent drains"))
                self._unloading[replica] = task  # held to its end; an unload clears retiring
                task.add_done_callback(lambda _t, r=replica: self._unloaded(r))
        if retired:
            self.changed()
        return retired

    def _unloaded(self, replica: Replica) -> None:
        self._unloading.pop(replica, None)
        self.changed()

    # --- replicas whose agent was lost -----------------------------------------------------------
    def revive(self, place: Place, spare: Optional[Place] = None) -> int:
        """Start again, in the background, every replica whose run ended by itself (its agent
        lost, or a crash): the first on ``place`` when no other runs, any other on ``spare``.
        Nothing while it drains. How many starts were begun."""
        if self.draining:
            return 0
        begun = 0
        for replica in self._replicas:
            if not replica.ended or replica.starting:
                continue
            others = any(r.running for r in self._replicas if r is not replica)
            seat = spare if others or begun else place
            if seat is None:
                continue
            _LOG.info("[%s] %s ended; starting it again", self.model_id, replica.replica_id)
            replica.begin(seat, self.load_wait_seconds).add_done_callback(self._revived)
            begun += 1
        return begun

    def _revived(self, start: "asyncio.Future[None]") -> None:
        """A revived start ended (a failure only logged); a load waiting may look again."""
        error = None if start.cancelled() else start.exception()
        if error is not None:
            _LOG.info("[%s] not started again: %s", self.model_id, error)
        self.changed()

    def status(self) -> dict:
        """The model, its replicas (each with its load, ``in_flight``) and its requests in
        flight."""
        replicas = [{**r.status(), "in_flight": self._load(r, q)}
                    for r, q in zip(self._replicas, self._queues, strict=True)]
        return {"model": self.model_id, "replicas": replicas, "in_flight": self.in_flight()}

    async def stop_all(self, reason: str) -> bool:
        stopped = any(r.running for r in self._replicas)
        for replica in self._replicas:
            await replica.unload(reason)
        self.changed()
        return stopped

    async def stop_if_idle(self, timeout_seconds: float) -> bool:
        """Unload each replica idle past ``timeout_seconds``; never one with a request still in
        flight, queued, or streaming."""
        if self.busy():
            return False
        stopped = False
        for replica in self._replicas:
            if await replica.stop_if_idle(timeout_seconds):
                stopped = True
        if stopped:
            self.changed()
        return stopped
