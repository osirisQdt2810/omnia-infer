"""Whether a request gets in.

    ClientAddress   who is asking, for the lockout: the last ``X-Forwarded-For`` hop
    AccessGuard     the one middleware: token, lockout, and the scope ``ScopePolicy`` names
    SocketGuard     the same checks on a WebSocket's handshake (1.5), which no HTTP middleware
                    sees; a refusal answers the handshake with the error body
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from omnia_infer.client.errors import STATUS_OF, ErrorBody, ErrorCode, ErrorDetail
from omnia_infer.core.telemetry import RequestContext
from omnia_infer.server.api.policy.scopes import ScopePolicy
from omnia_infer.server.services.tenancy.tokens import GRANTS, Permission

if TYPE_CHECKING:
    from fastapi import Request
    from starlette.types import ASGIApp, Receive, Scope, Send

    from omnia_infer.server.api.policy.limits import Lockout
    from omnia_infer.server.services.tenancy.tokens import TokenStore


class ClientAddress:
    @staticmethod
    def of(request: "Request | Any") -> str:
        """The LAST ``X-Forwarded-For`` hop across every such header (ngrok forwards the
        client's own header untouched and adds its own as a second one); the socket's address
        with no such header."""
        hops = [h.strip() for v in request.headers.getlist("x-forwarded-for")
               for h in v.split(",")]
        hops = [h for h in hops if h]
        if hops:
            return hops[-1]
        return request.client.host if request.client else "unknown"


class AccessGuard:
    """Every path but ``/health`` needs a token, one that grants the permission
    :class:`ScopePolicy` names for the route. Under tenancy (``[tenants]``) the request is
    labelled with the token's tenant."""

    OPEN_PATHS = frozenset({"/health", "/openapi.json", "/docs"})

    def __init__(self, tokens: "TokenStore", lockout: "Lockout", *,
                 tenancy: bool = False) -> None:
        self.tokens = tokens
        self.lockout = lockout
        self.tenancy = tenancy

    async def __call__(self, request: "Request", call_next):
        from omnia_infer.server.api.policy.errors import ErrorResponse

        client = ClientAddress.of(request)
        left = self.lockout.blocked(client)
        if left:
            return ErrorResponse(STATUS_OF[ErrorCode.LOCKED],
                                 "too many wrong tokens; try again later", ErrorCode.LOCKED,
                                 {"Retry-After": str(int(left) + 1)})
        if request.url.path in self.OPEN_PATHS:
            return await call_next(request)
        presented = self.presented_key(request.headers.get("authorization"),
                                       request.headers.get("x-api-key"))
        holder = self.tokens.verify(presented)
        if holder is None:
            self.lockout.failed(client)
            return ErrorResponse(STATUS_OF[ErrorCode.UNAUTHORIZED], "invalid or missing API key",
                                 ErrorCode.UNAUTHORIZED, {"WWW-Authenticate": "Bearer"})
        self.lockout.succeeded(client)
        request.state.holder = holder
        needed = ScopePolicy.scope_for(request.method, request.url.path)
        if not holder.permits(needed):
            return ErrorResponse(STATUS_OF[ErrorCode.FORBIDDEN], self.refusal(holder.name, needed),
                                 ErrorCode.FORBIDDEN)
        if self.tenancy:
            context = RequestContext.current()
            if context is not None:
                context.assign(holder.tenant)
        return await call_next(request)

    @staticmethod
    def refusal(name: str, needed: Permission) -> str:
        """Why a token is refused ``needed``: 0.15's words for what only ``admin`` grants."""
        if needed not in GRANTS["use"]:
            return ("this token may use the server but not change it; an admin token can "
                    "(omnia-infer token issue <name> --admin)")
        return (f"this token lacks the {needed.value} scope (omnia-infer token set {name} "
                f"--scope {needed.value})")

    @staticmethod
    def presented_key(authorization, x_api_key) -> str:
        """Pull the key out of whichever header the client used."""
        if authorization:
            parts = authorization.strip().split(None, 1)
            if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
                return parts[1].strip()
        return (x_api_key or "").strip()


class SocketGuard:
    """An ASGI middleware that checks a WebSocket's handshake as :class:`AccessGuard` checks a
    request (1.5): the lockout, the token (``Authorization`` or ``X-API-Key``), the scope
    :class:`ScopePolicy` names for ``WEBSOCKET <path>``; under tenancy the socket's
    :class:`RequestContext` carries the token's tenant. Every other scope passes untouched.

    A refusal answers the handshake with its status and the error body where the server can
    (the ASGI ``websocket.http.response`` extension), else closes it with 1008.
    """

    def __init__(self, app: "ASGIApp", guard: AccessGuard) -> None:
        self.app = app
        self.guard = guard

    async def __call__(self, scope: "Scope", receive: "Receive", send: "Send") -> None:
        if scope["type"] != "websocket":
            await self.app(scope, receive, send)
            return
        from starlette.requests import HTTPConnection

        connection = HTTPConnection(scope)
        guard = self.guard
        client = ClientAddress.of(connection)
        left = guard.lockout.blocked(client)
        if left:
            await self._deny(scope, receive, send, ErrorCode.LOCKED,
                             "too many wrong tokens; try again later",
                             {"Retry-After": str(int(left) + 1)})
            return
        holder = guard.tokens.verify(guard.presented_key(
            connection.headers.get("authorization"), connection.headers.get("x-api-key")))
        if holder is None:
            guard.lockout.failed(client)
            await self._deny(scope, receive, send, ErrorCode.UNAUTHORIZED,
                             "invalid or missing API key", {"WWW-Authenticate": "Bearer"})
            return
        guard.lockout.succeeded(client)
        needed = ScopePolicy.scope_for("WEBSOCKET", scope.get("path", ""))
        if not holder.permits(needed):
            await self._deny(scope, receive, send, ErrorCode.FORBIDDEN,
                             guard.refusal(holder.name, needed))
            return
        context, token = RequestContext.begin(connection.headers.get("x-request-id"))
        if guard.tenancy:
            context.assign(holder.tenant)
        try:
            await self.app(scope, receive, send)
        finally:
            RequestContext.end(token)

    @staticmethod
    async def _deny(scope: "Scope", receive: "Receive", send: "Send", code: str,
                    message: str, headers: "dict[str, str] | None" = None) -> None:
        message_in = await receive()
        if message_in.get("type") != "websocket.connect":
            return
        if "websocket.http.response" not in scope.get("extensions", {}):
            await send({"type": "websocket.close", "code": 1008})
            return
        body = json.dumps(ErrorBody(ErrorDetail(message, code)).to_dict()).encode("utf-8")
        raw = [(b"content-type", b"application/json"),
               (b"content-length", str(len(body)).encode("latin-1"))]
        raw += [(k.lower().encode("latin-1"), v.encode("latin-1"))
                for k, v in (headers or {}).items()]
        await send({"type": "websocket.http.response.start", "status": STATUS_OF[code],
                    "headers": raw})
        await send({"type": "websocket.http.response.body", "body": body})
