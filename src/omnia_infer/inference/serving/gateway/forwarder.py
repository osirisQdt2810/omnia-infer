"""``BrokeredForwarder``: how a gateway worker process forwards a request (its ``Forwarder``,
0.18): admitted at the supervisor, sent to the engine by the worker itself (D29).

It reads what the router reads of a request only where one process would: when the table's row
has a routing profile and lists a replica. It never tokenises (0.19, D31): where the row's
replicas stream KV events and the request has a full chunk (or token ids), its body goes with
the ``Admit`` (``PromptInput``; not over 1 MiB, UTF-8) and the supervisor keys it exactly as one
process does, in its own tokenizer lanes. The supervisor's broker
then admits it (``Admit``, with the request's digest and its tenant's flow); the grant's replica
gets the request; the ticket is released with the send's outcome (``DONE``, ``STREAMING``, or
``UNSENT`` / ``UNREACHABLE`` when nothing reached the engine, ``FAILED`` otherwise). A request
the supervisor has no pool for is ensured, and asked once more. With ``resend_unsent`` (agent
processes) one that never reached the engine is admitted and sent again, until the model's load
wait, exactly as one process resends.

Holds: ``GrantHandle`` (the replica a reply came from, as the relay tells it the stream ended)
and ``BrokeredForwarder``.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import TYPE_CHECKING, Callable, ClassVar, Mapping, Optional

from omnia_infer.core.telemetry import RequestContext
from omnia_infer.inference.serving.gateway.channel import NotRegistered, RemoteFailure
from omnia_infer.inference.serving.gateway.messages import (
    Admit,
    Admitted,
    FlowTerms,
    Outcome,
    PromptInput,
    RouteDigest,
)
from omnia_infer.inference.serving.gateway.sender import NotDelivered
from omnia_infer.inference.serving.prompts.engine import TokenizeCall
from omnia_infer.inference.serving.replicas.request_queue import LoadTimeout
from omnia_infer.inference.serving.routing.chooser import RouteChooser

if TYPE_CHECKING:
    from omnia_infer.client.schemas.values import ModelRef
    from omnia_infer.inference.serving.gateway.channel import AdmissionChannel
    from omnia_infer.inference.serving.gateway.sender import ReplicaSender
    from omnia_infer.inference.serving.metrics import RefMeter, ServingMetrics
    from omnia_infer.inference.serving.replicas.fairness import Flow
    from omnia_infer.inference.serving.routing.table.routes import ModelRoutes
    from omnia_infer.inference.serving.routing.table.source import RouteTableSource

_LOG = logging.getLogger(__name__)


class GrantHandle:
    """The replica a reply came from (a ``ReplicaHandle``): what its cached tokens are recorded
    into, and its stream's end told to the supervisor, once."""

    def __init__(self, channel: "AdmissionChannel", ticket: int, meter: "RefMeter",
                 ended: Callable[[], None] = lambda: None) -> None:
        """``ticket``: a streamed reply's (0: a whole one, nothing to tell); ``ended()``: what
        the worker's own count does once the stream ends."""
        self.meter = meter
        self._channel = channel
        self._ticket = ticket
        self._ended = ended
        self._told = False

    def finish_stream(self) -> None:
        """The streamed reply has ended: ``StreamEnded``, once."""
        if self._told or not self._ticket:
            return
        self._told = True
        self._ended()
        self._channel.stream_ended(self._ticket)


class BrokeredForwarder:
    """Forwards a worker's requests: admitted at the supervisor, sent from here."""

    #: The pause before a request that was not sent is sent again.
    resend_pause_seconds: ClassVar[float] = 0.1

    def __init__(self, channel: "AdmissionChannel", routes: "RouteTableSource",
                 sender: "ReplicaSender", metrics: "ServingMetrics", *,
                 load_wait_seconds: Callable[["ModelRef"], float],
                 on_admit: Callable[[float], None] = lambda _seconds: None) -> None:
        """``load_wait_seconds(ref)``: how long a request may wait to be sent (its resends'
        bound); ``on_admit(seconds)``: an admit's round trip, its wait at the supervisor
        aside."""
        self._channel = channel
        self._routes = routes
        self._sender = sender
        self._metrics = metrics
        self._load_wait = load_wait_seconds
        self._on_admit = on_admit

    async def forward(self, ref: "ModelRef", method: str, path: str, body: bytes,
                      headers: dict, *, flow: Optional["Flow"] = None) -> tuple:
        """``(response, replica)``: the replica a :class:`GrantHandle`.

        Raises:
            QueueFull, Displaced, LoadTimeout, Saturated, EnsureRefused, InsufficientMemory,
                DevicesInUse: the supervisor's refusal.
            KeyError: (``NotRegistered``) no pool of the model, even once ensured.
            ChannelLost: the supervisor is gone.
            httpx.HTTPError: the send failed once it may have reached the engine.
        """
        row = self._routes.routes(ref)
        request = RouteChooser.read(body, headers) if self._routed(row) else None
        prompt = (PromptInput.of(path, body) if request is not None and self._keyed(row) and (
            request.chunks or TokenizeCall.given_tokens(path, body) is not None) else None)
        context = RequestContext.current()
        digest = RouteDigest.of(request) if request is not None else None
        terms = FlowTerms.of(flow) if flow is not None else None
        loop = asyncio.get_running_loop()
        wait = self._load_wait(ref)
        deadline = loop.time() + wait
        first, ensured = True, False
        while True:
            admit = Admit(0, ref.id, ref.mode.value,
                          context.request_id if context is not None else "", digest, terms,
                          0.0 if first else max(0.001, deadline - loop.time()), prompt)
            first = False
            began = time.perf_counter()
            try:
                grant = await self._channel.admit(admit)
            except NotRegistered:
                if ensured:
                    raise
                ensured = True
                await self._ensure(ref)
                continue
            self._on_admit(time.perf_counter() - began - grant.waited_seconds)
            if grant.predicted_tokens is not None and context is not None \
                    and request is not None:
                context.note_prefix(grant.predicted_tokens, request.prompt_tokens)
            try:
                return await self._sent(ref, grant, method, path, body, headers)
            except NotDelivered as exc:
                if not grant.resend_unsent:
                    raise (exc.__cause__ or exc) from None
                if loop.time() + self.resend_pause_seconds >= deadline:
                    raise LoadTimeout(f"{ref.id!r} could not take the request within "
                                      f"{wait:.0f}s: {exc}") from exc
                _LOG.info("[%s] a request that was not sent is sent again: %s", ref.id, exc)
                await asyncio.sleep(self.resend_pause_seconds)

    @staticmethod
    def _routed(row: Optional["ModelRoutes"]) -> bool:
        """Whether the router reads the request: its row has a profile and lists a replica."""
        return row is not None and row.profile is not None and bool(row.replicas)

    @staticmethod
    def _keyed(row: "ModelRoutes") -> bool:
        """Whether the supervisor may key it: a replica of the row streams KV events."""
        return any(r.kv_block_tokens for r in row.replicas)

    async def _sent(self, ref: "ModelRef", grant: Admitted, method: str, path: str,
                    body: bytes, headers: Mapping[str, str]) -> tuple:
        """Send to ``grant``'s replica and release its ticket with the outcome."""
        try:
            response = await self._sender.send(grant, ref.id, method, path, body, headers)
        except NotDelivered as exc:
            self._channel.release(grant.ticket, Outcome.UNREACHABLE if exc.unreachable
                                  else Outcome.UNSENT)
            raise
        except BaseException:
            self._channel.release(grant.ticket, Outcome.FAILED)
            raise
        streamed = "text/event-stream" in response.headers.get("content-type", "")
        self._channel.release(grant.ticket, Outcome.STREAMING if streamed else Outcome.DONE)
        return response, GrantHandle(self._channel, grant.ticket if streamed else 0,
                                     self._metrics.for_ref(ref))

    async def _ensure(self, ref: "ModelRef") -> None:
        """Ask the supervisor to register ``ref``'s pool.

        Raises:
            RemoteFailure, SupervisorFailure: it cannot.
        """
        ensured = await self._channel.ensure(ref.id, ref.mode.value)
        RemoteFailure.check(ensured.error)
