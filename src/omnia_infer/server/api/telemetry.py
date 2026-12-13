"""The request id, the request metrics and the access line: one ASGI middleware, outermost, so a
request the access guard refuses (401, 403, 429) is counted, logged and answered with its id
too.

Holds: ``RouteLabel`` (the route template a request matches, for a label that never holds a raw
path) and ``TelemetryMiddleware`` (the middleware).

A client going away is seen where uvicorn says so, an ``http.disconnect`` message read before
the reply ended (a middleware in between may still close the reply cleanly afterwards), or as a
``send`` that fails. A disconnect before the response's headers leaves the status at 500:
nothing was answered. An exception no handler takes, raised before any answer went out, is
logged with its traceback and answered here: 500 ``internal_error``, with the id, so a caller
can quote the id that finds the traceback. Once the headers are out it is re-raised.

A reply is a stream when its ``Content-Type`` is ``text/event-stream``: only that one records
its first chunk and how long it streamed (a streamed audio reply does not).

Under tenancy a request whose token's tenant is known is also recorded per tenant
(``TenantMetrics``), and its access line names the tenant (a ``tenant`` field, `` for
<tenant>``); without tenancy the line is exactly as before.
"""

from __future__ import annotations

import logging
import re
import time
from typing import TYPE_CHECKING, Callable, ClassVar, Optional

from fastapi import Request
from starlette.routing import compile_path

from omnia_infer.client.errors import STATUS_OF, ErrorCode
from omnia_infer.core.telemetry import REQUEST_ID_HEADER, RequestContext
from omnia_infer.server.api.policy.access import ClientAddress
from omnia_infer.server.api.policy.errors import ErrorResponse

if TYPE_CHECKING:
    from fastapi import FastAPI
    from starlette.types import ASGIApp, Message, Receive, Scope, Send

    from omnia_infer.server.services.metrics import GatewayMetrics
    from omnia_infer.server.services.tenancy.metrics import TenantMetrics

_ACCESS = logging.getLogger("omnia_infer.access")
_LOG = logging.getLogger(__name__)
_HEADER = REQUEST_ID_HEADER.lower().encode("latin-1")


class RouteLabel:
    """The template of the route a request's path matches (``/admin/models/{model_id}``),
    whatever its method and whether or not it may call it; ``unmatched`` when none does.

    The templates are the app's contract (its OpenAPI paths) and its own top-level routes
    (``/docs``), read once, at the first request: by then every router is included.
    """

    UNMATCHED: ClassVar[str] = "unmatched"

    def __init__(self, app: "FastAPI") -> None:
        self._app = app
        self._table: Optional[list[tuple[re.Pattern, str]]] = None

    def of(self, scope: "Scope") -> str:
        path = scope.get("path", "")
        return next((template for pattern, template in self._templates()
                     if pattern.match(path)), self.UNMATCHED)

    def _templates(self) -> list[tuple[re.Pattern, str]]:
        if self._table is None:
            own = [r.path for r in self._app.router.routes
                   if isinstance(getattr(r, "path", None), str)]
            paths = dict.fromkeys([*self._app.openapi().get("paths", {}), *own])
            self._table = [(compile_path(path)[0], path) for path in paths]
        return self._table


class _Exchange:
    """What one request's messages showed: its status, and when its headers, its first body
    byte and its end went out, or when its client went away first."""

    def __init__(self) -> None:
        self.status = 500
        self.streaming = False
        self.headers_at: Optional[float] = None
        self.first_at: Optional[float] = None
        self.end_at: Optional[float] = None
        self.gone_at: Optional[float] = None

    @property
    def completed(self) -> bool:
        return self.end_at is not None and self.gone_at is None


class TelemetryMiddleware:
    """Gives each request its :class:`RequestContext`, echoes its id on the response, and once
    it is over records it in :class:`GatewayMetrics` and writes its access line (``/health``
    and ``/metrics`` answered, or left with no answer by a client gone first, at DEBUG: Omnia
    polls ``/health``; refused, at INFO)."""

    QUIET_ROUTES: ClassVar[frozenset[str]] = frozenset({"/health", "/metrics"})
    #: The methods a label may name; any other (h11 passes any token through) is ``other``, so
    #: no caller, with a token or without, can grow the registry one series per request.
    METHODS: ClassVar[frozenset[str]] = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE",
                                                   "HEAD", "OPTIONS"})

    def __init__(self, app: "ASGIApp", *, metrics: "GatewayMetrics", routes: RouteLabel,
                 clock: Callable[[], float] = time.perf_counter,
                 tenants: Optional["TenantMetrics"] = None) -> None:
        """``tenants``: tenancy's per-tenant instruments (None: tenancy is off)."""
        self.app = app
        self.metrics = metrics
        self.routes = routes
        self.clock = clock
        self.tenants = tenants

    async def __call__(self, scope: "Scope", receive: "Receive", send: "Send") -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        incoming = next((v.decode("latin-1") for k, v in scope.get("headers", ())
                         if k.lower() == _HEADER), None)
        context, token = RequestContext.begin(incoming)
        route = self.routes.of(scope)
        started = self.clock()
        exchange = _Exchange()
        echoed = (_HEADER, context.request_id.encode("latin-1"))

        async def receiving() -> "Message":
            message = await receive()
            if message["type"] == "http.disconnect" and exchange.end_at is None \
                    and exchange.gone_at is None:
                exchange.gone_at = self.clock()
            return message

        async def sending(message: "Message") -> None:
            if message["type"] == "http.response.start":
                headers = [(k, v) for k, v in message.get("headers", ()) if k.lower() != _HEADER]
                exchange.status = message["status"]
                exchange.streaming = any(k.lower() == b"content-type"
                                         and b"text/event-stream" in v for k, v in headers)
                exchange.headers_at = self.clock()
                message = {**message, "headers": [*headers, echoed]}
            await send(message)
            if message["type"] == "http.response.body":
                if exchange.first_at is None and message.get("body"):
                    exchange.first_at = self.clock()
                if not message.get("more_body", False):
                    exchange.end_at = self.clock()

        try:
            await self.app(scope, receiving, sending)
        except Exception:
            if exchange.headers_at is not None or exchange.gone_at is not None:
                raise
            _LOG.exception("%s failed", route)
            await ErrorResponse(STATUS_OF[ErrorCode.INTERNAL_ERROR],
                                f"the server failed on this request; its log has the details "
                                f"under request id {context.request_id}",
                                ErrorCode.INTERNAL_ERROR)(scope, receiving, sending)
        finally:
            try:
                self._record(scope, route, context, started, exchange)
            except Exception:  # never let recording hide what the request raised
                _ACCESS.exception("could not record a request")
            RequestContext.end(token)

    def _record(self, scope: "Scope", route: str, context: RequestContext, started: float,
                exchange: _Exchange) -> None:
        now = self.clock()
        seconds = (exchange.headers_at if exchange.headers_at is not None else now) - started
        outcome = "completed" if exchange.completed else "disconnected"
        first_chunk = stream_seconds = None
        if exchange.streaming:
            if exchange.first_at is not None:
                first_chunk = exchange.first_at - started
            ended = next((at for at in (exchange.gone_at, exchange.end_at) if at is not None), now)
            stream_seconds = ended - started
        method = scope.get("method", "")
        method = method if method in self.METHODS else "other"
        self.metrics.finished(route=route, method=method, status=exchange.status,
                              model=context.model, mode=context.mode, seconds=seconds,
                              first_chunk=first_chunk, stream_seconds=stream_seconds,
                              outcome=outcome)
        fields = {"request_id": context.request_id, "method": method, "route": route,
                  "status": exchange.status, "model": context.model, "mode": context.mode,
                  "seconds": round(seconds, 4), "outcome": outcome,
                  "client": ClientAddress.of(Request(scope))}
        said = f"{method} {route} {exchange.status} {seconds:.3f}s"
        if context.model:
            said += f" {context.model}/{context.mode}"
        if context.tenant:
            fields["tenant"] = context.tenant
            said += f" for {context.tenant}"
            if self.tenants is not None:
                self.tenants.finished(context.tenant, seconds, first_chunk)
        if first_chunk is not None:
            fields["first_chunk_seconds"] = round(first_chunk, 4)
            said += f" first chunk {first_chunk:.3f}s"
        if stream_seconds is not None:
            said += f" stream {stream_seconds:.3f}s {outcome}"
        said += f" from {fields['client']}"
        answered = exchange.headers_at is not None
        quiet = route in self.QUIET_ROUTES and (exchange.status < 400 or not answered)
        level = logging.DEBUG if quiet else logging.INFO
        _ACCESS.log(level, said, extra=fields)
