"""Whether a request gets in.

    ClientAddress   who is asking, for the lockout: the last ``X-Forwarded-For`` hop
    AccessGuard     the one middleware: token, lockout, and the scope ``ScopePolicy`` names
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from omnia_infer_client.errors import ErrorCode
from omnia_infer_client.schemas.common import Scope

from omnia_infer.server.api.policy.scopes import ScopePolicy

if TYPE_CHECKING:
    from fastapi import Request

    from omnia_infer.server.api.policy.limits import Lockout
    from omnia_infer.server.services.tokens import TokenStore


class ClientAddress:
    @staticmethod
    def of(request: "Request") -> str:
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
    """Every path but ``/health`` needs a token; a route whose scope is ``admin`` needs one
    with that scope too."""

    OPEN_PATHS = frozenset({"/health", "/openapi.json", "/docs"})

    def __init__(self, tokens: "TokenStore", lockout: "Lockout") -> None:
        self.tokens = tokens
        self.lockout = lockout

    async def __call__(self, request: "Request", call_next):
        from omnia_infer.server.api.policy.errors import ErrorResponse

        client = ClientAddress.of(request)
        left = self.lockout.blocked(client)
        if left:
            return ErrorResponse(429, "too many wrong tokens; try again later", ErrorCode.LOCKED,
                                 {"Retry-After": str(int(left) + 1)})
        if request.url.path in self.OPEN_PATHS:
            return await call_next(request)
        presented = self.presented_key(request.headers.get("authorization"),
                                       request.headers.get("x-api-key"))
        holder = self.tokens.verify(presented)
        if holder is None:
            self.lockout.failed(client)
            return ErrorResponse(401, "invalid or missing API key", ErrorCode.UNAUTHORIZED,
                                 {"WWW-Authenticate": "Bearer"})
        self.lockout.succeeded(client)
        request.state.holder = holder
        needed = ScopePolicy.scope_for(request.method, request.url.path)
        if needed is Scope.ADMIN and not holder.admin:
            return ErrorResponse(403, "this token may use the server but not change it; an "
                                 "admin token can (omnia-infer token issue <name> --admin)",
                                 ErrorCode.FORBIDDEN)
        return await call_next(request)

    @staticmethod
    def presented_key(authorization, x_api_key) -> str:
        """Pull the key out of whichever header the client used."""
        if authorization:
            parts = authorization.strip().split(None, 1)
            if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
                return parts[1].strip()
        return (x_api_key or "").strip()
