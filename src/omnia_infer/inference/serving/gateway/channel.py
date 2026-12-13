"""``AdmissionChannel``: a gateway worker's end of the gateway channel (``omnia.gateway.v1``,
D30): one loopback stream to its supervisor, opened with ``Hello`` and ``Welcome``, carrying
every call of the worker's requests at once (each answered by its call id, in any order).

A call whose request is cancelled (its client went away) is cancelled at the supervisor too
(``Cancel``), so it leaves its waiting room; a grant that arrives for a call already gone is
released at once (``UNSENT``). A refusal is raised as the serving layer's own exception with the
supervisor's words, so the worker answers byte for byte what one process would. Pings are
answered, metrics pulls answered from the worker's registry, and ``Drain`` passed on. Once the
stream ends every call waiting is failed with :class:`ChannelLost`; a release or a stream's end
said after that is dropped (the supervisor has released everything of this worker already).

Holds: ``ChannelLost``, ``NotRegistered`` (the supervisor has no pool of the model),
``RemoteFailure`` (a refusal the supervisor raised, answered as it raised it),
``SupervisorFailure`` (a call it failed on) and ``AdmissionChannel``.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import logging
import os
from typing import Any, Callable, ClassVar, Optional

from omnia_infer.core.envelope import Envelope, EnvelopeError, FrameTooLarge
from omnia_infer.core.errors import InferFailure
from omnia_infer.core.telemetry.merge import MetricFamilies
from omnia_infer.core.wire import UINT32_MAX, WireError
from omnia_infer.devices import DevicesInUse
from omnia_infer.inference.engines.launch import InsufficientMemory
from omnia_infer.inference.serving.gateway.frames import HotFrames
from omnia_infer.inference.serving.gateway.messages import (
    GATEWAY_PROTOCOL,
    Admit,
    Admitted,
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
    Outcome,
    Ping,
    Pong,
    Ready,
    RefusalReason,
    Refused,
    Release,
    Resolve,
    Resolved,
    StreamEnded,
    Welcome,
)
from omnia_infer.inference.serving.replicas.request_queue import (
    Displaced,
    LoadTimeout,
    QueueFull,
)
from omnia_infer.inference.serving.routing.saturation import Saturated
from omnia_infer.inference.serving.routing.table.source import EnsureRefused

_LOG = logging.getLogger(__name__)


class ChannelLost(ConnectionError):
    """The supervisor's stream ended (or broke) before the call was answered."""


class NotRegistered(KeyError):
    """The supervisor has no pool of the model (it was removed): ensure it, and ask again."""


class RemoteFailure(InferFailure):
    """A refusal the supervisor raised for a worker's call (``Resolve``, ``Ensure``): its code,
    status, extra fields and ``Retry-After`` as raised, so the worker's answer is byte for byte
    the one-process one."""

    def __init__(self, failure: Failure) -> None:
        super().__init__(failure.message, **{label.name: label.value
                                             for label in failure.extra})
        self.code = failure.code
        self._status = failure.status
        if failure.retry_after is not None:
            self.retry_after = failure.retry_after

    @property
    def status(self) -> int:
        return self._status

    @staticmethod
    def check(failure: Optional[Failure]) -> None:
        """Raise what ``failure`` says (nothing for None).

        Raises:
            RemoteFailure: a refusal with an error code.
            SupervisorFailure: a failure no code names (the worker answers 500).
        """
        if failure is None:
            return
        if not failure.code:
            raise SupervisorFailure(failure.message)
        raise RemoteFailure(failure)


class SupervisorFailure(RuntimeError):
    """The supervisor failed on a worker's call with no error code (the worker answers 500)."""


class AdmissionChannel:
    """The worker's stream to its supervisor."""

    #: How long the supervisor may take to welcome the worker.
    welcome_seconds: ClassVar[float] = 10.0

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, *,
                 worker_id: str) -> None:
        self.worker_id = worker_id
        self._reader = reader
        self._writer = writer
        self._call = 0
        self._pending: dict[int, asyncio.Future] = {}
        self._closed = asyncio.Event()
        self._on_drain: list[Callable[[], None]] = []
        #: The supervisor said ``Drain`` (kept for a callback registered after it).
        self._drained = False
        self._metrics: Callable[[], MetricFamilies] = MetricFamilies
        self._reading: Optional[asyncio.Task] = None

    @classmethod
    async def connect(cls, address: str, *, worker_id: str, secret: str,
                      version: str) -> tuple[AdmissionChannel, Welcome]:
        """Open the stream to ``address`` (``host:port``) and say hello.

        Raises:
            PermissionError: the supervisor closed the stream instead of welcoming this worker
                (a wrong secret, protocol or version).
            OSError: it could not be reached.
        """
        host, _, port = address.rpartition(":")
        reader, writer = await asyncio.open_connection(host, int(port))
        hello = Hello(worker_id, os.getpid(), version, GATEWAY_PROTOCOL, secret)
        Envelope.write(writer, Frame.of(hello).dumps())
        try:
            payload = await asyncio.wait_for(Envelope.read(reader), cls.welcome_seconds)
            welcome = Frame.loads(payload).welcome if payload is not None else None
        except (asyncio.TimeoutError, EnvelopeError, WireError, ConnectionError):
            welcome = None
        if welcome is None:
            writer.close()
            raise PermissionError("the supervisor did not welcome this gateway worker (a "
                                  "wrong secret, protocol or version)")
        channel = cls(reader, writer, worker_id=worker_id)
        channel._reading = asyncio.ensure_future(channel._read())
        return channel, welcome

    # --- calls ---------------------------------------------------------------------------------
    async def admit(self, admit: Admit) -> Admitted:
        """``admit``'s grant. Cancelled, it is cancelled at the supervisor too (or, granted
        meanwhile, released unsent).

        Raises:
            QueueFull, Displaced, LoadTimeout, Saturated, EnsureRefused, InsufficientMemory,
                DevicesInUse: the supervisor's refusal, in its words.
            NotRegistered: the supervisor has no pool of the model.
            ChannelLost: the stream ended first.
        """
        call = self._next_call()
        future = self._ask(call, dataclasses.replace(admit, call=call))
        try:
            reply = await future
        except asyncio.CancelledError:
            if future.done() and not future.cancelled() and future.exception() is None \
                    and isinstance(future.result(), Admitted):
                self.release(future.result().ticket, Outcome.UNSENT)
            else:
                self._send(Cancel(call))
            raise
        finally:
            self._pending.pop(call, None)
        if isinstance(reply, Refused):
            raise self.refusal(reply)
        return reply

    async def resolve(self, kind: str, model: str, mode: str) -> Resolved:
        """The supervisor's answer to which model and mode a request runs on.

        Raises:
            ChannelLost: the stream ended first.
        """
        return await self._answer(lambda call: Resolve(call, kind, model, mode))

    async def ensure(self, model: str, mode: str) -> Ensured:
        """The supervisor's answer once it has registered the pool (or why it cannot).

        Raises:
            ChannelLost: the stream ended first.
        """
        return await self._answer(lambda call: Ensure(call, model, mode))

    async def _answer(self, message: Callable[[int], Any]) -> Any:
        call = self._next_call()
        try:
            return await self._ask(call, message(call))
        finally:
            self._pending.pop(call, None)

    def _ask(self, call: int, message: Any) -> asyncio.Future:
        future = asyncio.get_running_loop().create_future()
        if self._closed.is_set():
            future.set_exception(ChannelLost("the supervisor is gone"))
            return future
        self._pending[call] = future
        try:
            self._send(message)
        except FrameTooLarge:
            del self._pending[call]
            raise
        return future

    def _next_call(self) -> int:
        while True:
            self._call = self._call % UINT32_MAX + 1
            if self._call not in self._pending:
                return self._call

    # --- one-way -------------------------------------------------------------------------------
    def release(self, ticket: int, outcome: Outcome) -> None:
        """``ticket``'s send is over, with ``outcome``."""
        self._send(Release(ticket, outcome))

    def stream_ended(self, ticket: int) -> None:
        """``ticket``'s streamed reply has ended."""
        self._send(StreamEnded(ticket))

    def ready(self) -> None:
        """It accepts on the shared socket now."""
        self._send(Ready())

    def bye(self, in_flight: int = 0) -> None:
        """Drained: its last words, its metrics as they end (an unasked ``MetricsSnapshot``,
        call 0, so the supervisor keeps what it counted since the last scrape), then ``Bye``."""
        if self._metrics is not None:
            try:
                self._send(MetricsSnapshot(0, self._metrics().families))
            except FrameTooLarge as exc:
                _LOG.warning("this worker's last metrics are too large for one frame: %s", exc)
        self._send(Bye(in_flight))

    def on_drain(self, callback: Callable[[], None]) -> None:
        """Call ``callback()`` when the supervisor says ``Drain``: at once if it has said so
        already (a drain while the worker still waited for its first route table)."""
        self._on_drain.append(callback)
        if self._drained:
            callback()

    def on_metrics(self, render: Callable[[], MetricFamilies]) -> None:
        """Answer the supervisor's metrics pulls with ``render()``."""
        self._metrics = render

    async def closed(self) -> None:
        """Once the stream has ended: the supervisor is gone (or closed it)."""
        await self._closed.wait()

    @property
    def is_closed(self) -> bool:
        return self._closed.is_set()

    async def aclose(self) -> None:
        """Close the stream (after ``Bye``) and wait for its reader to end."""
        with contextlib.suppress(Exception):
            self._writer.close()
        if self._reading is not None:
            self._reading.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._reading
        self._lost()

    # --- the stream ----------------------------------------------------------------------------
    def _send(self, message: Any) -> None:
        """Raises: FrameTooLarge: ``message`` is over a frame's size (the stream is intact)."""
        if self._closed.is_set():
            return
        try:
            Envelope.write(self._writer, HotFrames.dumps(message))
        except (ConnectionError, RuntimeError) as exc:
            _LOG.warning("the gateway channel is broken: %s", exc)
            self._lost()

    async def _read(self) -> None:
        try:
            while (payload := await Envelope.read(self._reader)) is not None:
                self._dispatch(HotFrames.body(payload))
        except (EnvelopeError, WireError, ConnectionError) as exc:
            _LOG.warning("the gateway channel broke: %s", exc)
        finally:
            self._lost()

    def _lost(self) -> None:
        """The stream is over: every waiting call fails."""
        if self._closed.is_set():
            return
        self._closed.set()
        for future in self._pending.values():
            if not future.done():
                future.set_exception(ChannelLost("the supervisor is gone"))
        self._pending.clear()

    def _dispatch(self, message: Any) -> None:
        if isinstance(message, (Admitted, Refused, Resolved, Ensured)):
            future = self._pending.get(message.call)
            if future is not None and not future.done():
                future.set_result(message)
            elif isinstance(message, Admitted):
                self.release(message.ticket, Outcome.UNSENT)  # its request is gone already
        elif isinstance(message, Ping):
            self._send(Pong(message.seq))
        elif isinstance(message, MetricsPull):
            try:
                self._send(MetricsSnapshot(message.call, self._metrics().families))
            except FrameTooLarge as exc:
                # Not answered: that scrape counts it a miss and leaves its families out.
                _LOG.warning("this worker's metrics are too large for one frame: %s", exc)
        elif isinstance(message, Drain):
            self._drained = True
            for callback in self._on_drain:
                callback()

    @staticmethod
    def refusal(refused: Refused) -> Exception:
        """The serving layer's exception ``refused`` stands for, in the supervisor's words."""
        message = refused.message
        reason = refused.reason
        if reason is RefusalReason.QUEUE_FULL:
            return QueueFull(message)
        if reason is RefusalReason.DISPLACED:
            return Displaced(message)
        if reason is RefusalReason.LOAD_TIMEOUT:
            return LoadTimeout(message)
        if reason is RefusalReason.SATURATED:
            return Saturated(message, retry_after=refused.retry_after)
        if reason is RefusalReason.ENGINE_BUSY:
            return EnsureRefused(message)
        if reason is RefusalReason.INSUFFICIENT_MEMORY:
            return InsufficientMemory(message)
        if reason is RefusalReason.IN_USE_BY_ANOTHER_USER:
            return DevicesInUse(message)
        if reason is RefusalReason.NOT_REGISTERED:
            return NotRegistered(message)
        return ChannelLost(f"the supervisor could not admit the request: {message}")
