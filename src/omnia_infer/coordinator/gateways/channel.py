"""``GatewayChannel``: the supervisor's end of the gateway channel (``omnia.gateway.v1``, D30), a
loopback TCP server every gateway worker process holds one stream to.

A stream opens with ``Hello``: the run's secret (compared in constant time), protocol 1 and this
version, or it is closed (the worker exits 2). Each worker's ``Admit`` goes to the
:class:`~omnia_infer.coordinator.gateways.broker.AdmissionBroker`, ``Resolve`` and ``Ensure`` to the
model resolver, and the answers come back on the same stream, in the order they are ready.
Every second each worker is pinged; its last ``Pong`` is what the fleet fences it by. A scrape
pulls every ready worker's metrics, within a second; a worker that misses it is counted, and
shows what it last showed. Once a stream ends (or breaks the framing), its worker is forgotten:
the broker releases everything it held, :attr:`GatewayChannel.on_forget` drops its quota
holdings, and what it last showed of its counters is kept (``RetiredSums``), so a merged counter
never goes down across a kill or a recycle (1.0).

Holds: ``WorkerSession`` (one worker's stream), ``ScrapeMisses`` (where a missed scrape is
counted) and ``GatewayChannel``.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import logging
import time
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Optional, Protocol

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.core.contracts.envelope import Envelope, EnvelopeError, FrameTooLarge
from omnia_infer.core.contracts.gateway.frames import HotFrames
from omnia_infer.core.contracts.gateway.messages import (
    GATEWAY_PROTOCOL,
    Admit,
    Bye,
    Cancel,
    Drain,
    Ensure,
    Ensured,
    Failure,
    Frame,
    Hello,
    MetricsPull,
    MetricsSnapshot,
    Ping,
    Pong,
    Ready,
    Release,
    Resolve,
    Resolved,
    StreamEnded,
    Welcome,
)
from omnia_infer.core.contracts.wire import UINT32_MAX, WireError
from omnia_infer.core.errors import InferFailure, retry_after_of
from omnia_infer.core.telemetry.merge import Label, MetricFamilies, RetiredSums

if TYPE_CHECKING:
    from omnia_infer.coordinator.gateways.broker import AdmissionBroker
    from omnia_infer.core.contracts.admission.directory import ModelDirectory

_LOG = logging.getLogger(__name__)


class WorkerSession:
    """One worker's stream: who it is, what it has said, and what is pending on it."""

    def __init__(self, worker_id: str, pid: int, writer: asyncio.StreamWriter,
                 now: float) -> None:
        self.worker_id = worker_id
        self.pid = pid
        self.writer = writer
        #: When it last answered a ping (or said hello).
        self.last_pong = now
        self.ready = False
        self.draining = False
        self.said_bye = False
        self.closed = False
        #: Calls being answered (admits, ensures), cancelled when it is forgotten.
        self.tasks: set[asyncio.Task] = set()
        #: Metrics pulls waiting for its snapshot: call -> future.
        self.pulls: dict[int, asyncio.Future] = {}
        #: What it answered its last pull (shown for it when it misses one, kept once it ends).
        self.last_metrics: Optional[MetricFamilies] = None

    def send(self, message: Any) -> None:
        """Queue ``message`` as a frame; nothing once the stream is closed."""
        if self.closed:
            return
        try:
            Envelope.write(self.writer, HotFrames.dumps(message))
        except (ConnectionError, RuntimeError, FrameTooLarge) as exc:
            _LOG.warning("gateway worker %s: a frame could not be sent: %s", self.worker_id, exc)

    def close(self) -> None:
        self.closed = True
        for task in self.tasks:
            task.cancel()
        for pull in self.pulls.values():
            pull.cancel()
        with contextlib.suppress(Exception):
            self.writer.close()


class ScrapeMisses(Protocol):
    """Where a worker that did not answer a metrics scrape in time is counted."""

    def missed(self, count: int) -> None: ...


class GatewayChannel:
    """Hears every gateway worker of this supervisor."""

    #: How often each worker is pinged.
    ping_seconds: ClassVar[float] = 1.0
    #: How long a scrape waits for each worker's metrics.
    pull_seconds: ClassVar[float] = 1.0
    #: How long a new stream may take to say hello.
    hello_seconds: ClassVar[float] = 10.0

    def __init__(self, broker: "AdmissionBroker", directory: "ModelDirectory", secret: str, *,
                 version: str, welcome: Callable[[int], Welcome],
                 on_forget: Callable[[str], None] = lambda _worker: None,
                 metrics: Optional[ScrapeMisses] = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        """``welcome(pid)``: what a worker of that pid is told (its socket shared with that
        pid, on Windows); ``on_forget(worker_id)``: called once a worker is gone (its quota
        holdings dropped)."""
        self._broker = broker
        self._directory = directory
        self._secret = secret.encode()
        self._version = version
        self._welcome = welcome
        self.on_forget = on_forget
        self._metrics = metrics
        self._clock = clock
        self._sessions: dict[str, WorkerSession] = {}
        #: Drain was told: a worker that connects from now on is told it at once.
        self._draining = False
        self._server: Optional[asyncio.Server] = None
        self._pull = 0
        self._ping = 0
        #: What forgotten workers last showed of their counters and histograms.
        self._retired = RetiredSums()

    # --- lifecycle -----------------------------------------------------------------------------
    async def start(self) -> int:
        """Listen on a loopback port of its own; the port."""
        self._server = await asyncio.start_server(self._connection, "127.0.0.1", 0)
        return self._server.sockets[0].getsockname()[1]

    async def stop(self) -> None:
        """Stop listening and close every stream (each worker forgotten)."""
        server, self._server = self._server, None
        if server is not None:
            server.close()
        for worker_id in list(self._sessions):
            self.forget(worker_id)
        if server is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(server.wait_closed(), 1.0)

    # --- what the fleet reads and does ---------------------------------------------------------
    def connected(self) -> dict[str, float]:
        """Every worker with a stream -> when it last answered a ping (this channel's clock)."""
        return {worker_id: s.last_pong for worker_id, s in self._sessions.items()}

    def ready(self) -> set[str]:
        """The workers that said ``Ready`` (they accept on the shared socket)."""
        return {worker_id for worker_id, s in self._sessions.items() if s.ready}

    def drain_all(self) -> None:
        """Tell every worker to drain: stop accepting, finish, say ``Bye``, exit; one that
        connects later (started just before) is told as it connects."""
        self._draining = True
        for session in self._sessions.values():
            session.draining = True
            session.send(Drain())

    def drain(self, worker_id: str) -> None:
        """Tell ``worker_id`` to drain (a recycle replaced it); nothing for one not connected."""
        session = self._sessions.get(worker_id)
        if session is not None and not session.draining:
            session.draining = True
            session.send(Drain())

    def settled(self, worker_id: str) -> bool:
        """Whether nothing more can come from ``worker_id``: no stream held, or it said
        ``Bye`` (every frame before it, its final metrics among them, already read)."""
        session = self._sessions.get(worker_id)
        return session is None or session.said_bye or session.closed

    def forget(self, worker_id: str) -> None:
        """``worker_id`` is gone: its stream closed, everything it held released, its quota
        holdings dropped. Nothing for a worker it does not hold."""
        session = self._sessions.pop(worker_id, None)
        if session is None:
            return
        session.close()
        if session.last_metrics is not None:
            self._retired.add(session.last_metrics)
        released = self._broker.forget(worker_id)
        self.on_forget(worker_id)
        _LOG.info("gateway worker %s forgotten (%d ticket(s) released)", worker_id, released)

    async def families(self) -> list[MetricFamilies]:
        """Every ready worker's metrics, pulled now (one that has not answered within
        :attr:`pull_seconds` counted, and shown as it last answered), then what forgotten
        workers last showed of their counters."""
        pulls: dict[asyncio.Future, WorkerSession] = {}
        for session in list(self._sessions.values()):
            if not session.ready or session.closed:
                continue
            self._pull = self._pull % UINT32_MAX + 1
            future = asyncio.get_running_loop().create_future()
            session.pulls[self._pull] = future
            session.send(MetricsPull(self._pull))
            pulls[future] = session
        retired = self._retired.families()
        tail = [retired] if retired.families else []
        if not pulls:
            return tail
        done, pending = await asyncio.wait(pulls, timeout=self.pull_seconds)
        for future in pending:
            future.cancel()
        found: list[MetricFamilies] = []
        missed = 0
        for future, session in pulls.items():
            if future not in done or future.cancelled():
                missed += 1
            if session.last_metrics is not None:
                found.append(session.last_metrics)
        if missed and self._metrics is not None:
            self._metrics.missed(missed)
        return found + tail

    # --- one stream ----------------------------------------------------------------------------
    async def _connection(self, reader: asyncio.StreamReader,
                          writer: asyncio.StreamWriter) -> None:
        session: Optional[WorkerSession] = None
        try:
            hello = await asyncio.wait_for(self._hello(reader), self.hello_seconds)
            if hello is None:
                return
            session = self._open(hello, writer)
            pinging = asyncio.ensure_future(self._pinging(session))
            try:
                while (payload := await Envelope.read(reader)) is not None:
                    self._dispatch(session, HotFrames.body(payload))
            finally:
                pinging.cancel()
        except (asyncio.TimeoutError, EnvelopeError, WireError, ConnectionError) as exc:
            who = session.worker_id if session is not None else "a gateway worker"
            _LOG.warning("%s: the gateway channel broke: %s", who, exc)
        finally:
            if session is not None and self._sessions.get(session.worker_id) is session:
                self.forget(session.worker_id)
            with contextlib.suppress(Exception):
                writer.close()

    async def _hello(self, reader: asyncio.StreamReader) -> Optional[Hello]:
        """The stream's first frame, if it is a ``Hello`` this supervisor takes."""
        payload = await Envelope.read(reader)
        hello = Frame.loads(payload).hello if payload is not None else None
        if hello is None:
            _LOG.warning("a gateway worker's stream did not open with Hello: refused")
            return None
        if not hmac.compare_digest(hello.secret.encode(), self._secret):
            _LOG.warning("gateway worker %s presented a wrong secret: refused", hello.worker_id)
            return None
        if hello.protocol != GATEWAY_PROTOCOL or hello.version != self._version:
            _LOG.warning("gateway worker %s speaks protocol %d of %s, not %d of %s: refused",
                         hello.worker_id, hello.protocol, hello.version or "?",
                         GATEWAY_PROTOCOL, self._version)
            return None
        return hello

    def _open(self, hello: Hello, writer: asyncio.StreamWriter) -> WorkerSession:
        """A worker taken: an older stream of the same id is forgotten first."""
        self.forget(hello.worker_id)
        session = WorkerSession(hello.worker_id, hello.pid, writer, self._clock())
        self._sessions[hello.worker_id] = session
        session.send(self._welcome(hello.pid))
        _LOG.info("gateway worker %s connected (pid %d)", hello.worker_id, hello.pid)
        if self._draining:
            session.draining = True
            session.send(Drain())
        return session

    async def _pinging(self, session: WorkerSession) -> None:
        while not session.closed:
            await asyncio.sleep(self.ping_seconds)
            self._ping = self._ping % UINT32_MAX + 1
            session.send(Ping(self._ping))

    def _dispatch(self, session: WorkerSession, message: Any) -> None:
        """One frame from ``session``'s worker; a kind this supervisor does not know is
        ignored."""
        worker_id = session.worker_id
        if isinstance(message, Admit):
            self._spawn(session, self._admitted(session, message))
        elif isinstance(message, Release):
            self._broker.release(worker_id, message.ticket, message.outcome)
        elif isinstance(message, StreamEnded):
            self._broker.stream_ended(worker_id, message.ticket)
        elif isinstance(message, Cancel):
            self._broker.cancel(worker_id, message.call)
        elif isinstance(message, Resolve):
            session.send(self._resolved(message))
        elif isinstance(message, Ensure):
            self._spawn(session, self._ensured(session, message))
        elif isinstance(message, Pong):
            session.last_pong = self._clock()
        elif isinstance(message, MetricsSnapshot):
            if message.call == 0:  # unasked: its metrics as it ends (1.0), kept once it is gone
                session.last_metrics = MetricFamilies(message.families)
                return
            families = MetricFamilies(message.families)
            session.last_metrics = families  # before it can be forgotten: kept then
            pull = session.pulls.pop(message.call, None)
            if pull is not None and not pull.done():
                pull.set_result(families)
        elif isinstance(message, Ready):
            session.ready = True
            session.last_pong = self._clock()
            _LOG.info("gateway worker %s ready", worker_id)
        elif isinstance(message, Bye):
            session.said_bye = True

    @staticmethod
    def _spawn(session: WorkerSession, call: Any) -> None:
        task = asyncio.ensure_future(call)
        session.tasks.add(task)
        task.add_done_callback(session.tasks.discard)

    async def _admitted(self, session: WorkerSession, admit: Admit) -> None:
        session.send(await self._broker.admit(session.worker_id, admit))

    def _resolved(self, resolve: Resolve) -> Resolved:
        """The model and mode a request runs on, as the resolver answers it here."""
        try:
            mode = Mode(resolve.mode) if resolve.mode else None
            ref = self._directory.resolve(resolve.kind, resolve.model, mode)
        except Exception as exc:  # every refusal travels: the worker answers it
            return Resolved(resolve.call, error=self.failure(exc))
        return Resolved(resolve.call, ref.id, ref.mode.value)

    async def _ensured(self, session: WorkerSession, ensure: Ensure) -> None:
        try:
            self._directory.ensure(ModelRef(ensure.model, Mode(ensure.mode)))
        except Exception as exc:  # every refusal travels: the worker answers it
            session.send(Ensured(ensure.call, self.failure(exc)))
            return
        session.send(Ensured(ensure.call))

    @staticmethod
    def failure(exc: BaseException) -> Failure:
        """``exc`` as a worker answers it: an ``InferFailure``'s code, status, extra fields (in
        their order) and ``Retry-After``; anything else a failure with no code (500)."""
        if isinstance(exc, InferFailure):
            return Failure(exc.code, exc.message, exc.status,
                           tuple(Label(k, str(v)) for k, v in exc.extra.items()),
                           retry_after_of(exc))
        _LOG.error("a gateway worker's call failed here", exc_info=exc)
        return Failure("", str(exc) or type(exc).__name__, 500)
