"""``LineAdmission``: how a gateway worker process asks for a place (0.18): at the supervisor, over
the line; the request is sent to the engine by the worker itself (D29).

It reads what the router reads of a request only where one process would: when the table's row
has a routing profile and lists a replica. It never tokenises (0.19, D31): where the row's
replicas stream KV events and the request has a full chunk (or token ids), its body goes with
the ``Admit`` (``PromptInput``; not over 1 MiB, UTF-8) and the supervisor keys it exactly as one
process does, in its own tokenizer lanes. A request the supervisor has no pool for is ensured, and
asked for once more.

Holds: ``LineGrant`` (the place: its ticket at the supervisor), ``EngineConnections`` (the
worker's own to this machine's engines and to the other machines' proxies) and ``LineAdmission``.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Callable, Optional, Union

import httpx

from omnia_infer.core.contracts.admission.grant import Admission, Ask, Grant, Outcome, Target
from omnia_infer.core.contracts.gateway.messages import Admit, Admitted, FlowTerms, PromptInput
from omnia_infer.core.telemetry import RequestContext
from omnia_infer.gateway.link.channel import NotRegistered, RemoteFailure
from omnia_infer.router.chooser import RouteChooser
from omnia_infer.router.prompts.engine import TokenizeCall

if TYPE_CHECKING:
    import ssl

    from omnia_infer.client.schemas.values import ModelRef
    from omnia_infer.core.contracts.routing.routes import ModelRoutes
    from omnia_infer.core.contracts.routing.source import RouteTableSource
    from omnia_infer.gateway.link.channel import AdmissionChannel


class LineGrant(Grant):
    """A place the supervisor gave: settled, and its stream's end told, over the line."""

    def __init__(self, channel: "AdmissionChannel", admitted: Admitted, target: Target) -> None:
        self.key, self.target = admitted.key, target
        self.resend_unsent = admitted.resend_unsent
        self._channel, self._ticket = channel, admitted.ticket
        self._streaming = False

    def settle(self, outcome: Outcome) -> None:
        self._streaming = outcome is Outcome.STREAMING
        self._channel.release(self._ticket, outcome)

    def stream_ended(self) -> None:
        if self._streaming:
            self._streaming = False
            self._channel.stream_ended(self._ticket)


class EngineConnections:
    def __init__(self, *, verify: Union["ssl.SSLContext", bool] = True) -> None:
        """``verify``: what a node proxy's certificate is checked against."""
        self._local = httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=10.0))
        self._nodes = httpx.AsyncClient(verify=verify, trust_env=False,
                                        timeout=httpx.Timeout(600.0, connect=5.0))

    def target(self, admitted: Admitted) -> Target:
        return Target(admitted.base_url, self._nodes if admitted.proxied else self._local,
                      admitted.proxied, admitted.headers)

    async def aclose(self) -> None:
        await self._local.aclose()
        await self._nodes.aclose()


class LineAdmission(Admission):
    def __init__(self, channel: "AdmissionChannel", routes: "RouteTableSource",
                 connections: EngineConnections, *, default_wait_seconds: float,
                 on_admit: Callable[[float], None] = lambda _seconds: None) -> None:
        """``default_wait_seconds``: how long a request may wait to be sent, for a model the table
        does not list; ``on_admit(seconds)``: an admit's round trip, its wait at the supervisor
        aside."""
        self._channel = channel
        self._routes = routes
        self._connections = connections
        self._default_wait = default_wait_seconds
        self._on_admit = on_admit

    def wait_seconds(self, ref: "ModelRef") -> float:
        row = self._routes.routes(ref)
        return (row.limits.load_wait_seconds if row is not None else 0.0) or self._default_wait

    async def admit(self, ask: Ask) -> LineGrant:
        """A place, given by the supervisor.

        Raises:
            NotNow: the supervisor's refusal.
            KeyError: (``NotRegistered``) no pool of the model, even once ensured.
            ChannelLost: the supervisor is gone.
        """
        ref, row, context = ask.ref, self._routes.routes(ask.ref), RequestContext.current()
        request = RouteChooser.read(ask.body, ask.headers) if self._routed(row) else None
        prompt = (PromptInput.of(ask.path, ask.body)
                  if request is not None and self._keyed(row) and (
                      request.chunks or TokenizeCall.given_tokens(ask.path, ask.body) is not None)
                  else None)
        admit = Admit(0, ref.id, ref.mode.value, context.request_id if context is not None else "",
                      request.digest() if request is not None else None,
                      FlowTerms.of(ask.flow) if ask.flow is not None else None,
                      ask.wait_seconds, prompt)
        try:
            admitted = await self._asked(admit)
        except NotRegistered:
            RemoteFailure.check((await self._channel.ensure(ref.id, ref.mode.value)).error)
            admitted = await self._asked(admit)
        if admitted.predicted_tokens is not None and context is not None and request is not None:
            context.note_prefix(admitted.predicted_tokens, request.prompt_tokens)
        return LineGrant(self._channel, admitted, self._connections.target(admitted))

    async def _asked(self, admit: Admit) -> Admitted:
        began = time.perf_counter()
        admitted = await self._channel.admit(admit)
        self._on_admit(time.perf_counter() - began - admitted.waited_seconds)
        return admitted

    @staticmethod
    def _routed(row: Optional["ModelRoutes"]) -> bool:
        """Whether the router reads the request: its row has a profile and lists a replica."""
        return row is not None and row.profile is not None and bool(row.replicas)

    @staticmethod
    def _keyed(row: "ModelRoutes") -> bool:
        """Whether the supervisor may key it: a replica of the row streams KV events."""
        return any(r.kv_block_tokens for r in row.replicas)
