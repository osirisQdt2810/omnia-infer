"""The one place that decides whether a request gets in: :class:`AccessGuard`.

Every path but ``/health`` needs a token, checked in ONE middleware that runs before any route,
so no route can forget it. A request that is authorised may start its model (lazily, on a free
device); nothing unauthorised ever can.
"""

from __future__ import annotations

from typing import Optional

from fastapi import Request

from omnia_infer.server.access.lockout import Lockout
from omnia_infer.server.access.tokens import TokenStore
from omnia_infer.server.error_response import ErrorResponse


class AccessGuard:
    """The gateway's middleware: the token, the lockout, and the admin scope a route needs."""

    #: The only paths answered without a token. Matched exactly: "/health/" is not one of them.
    OPEN_PATHS = frozenset({"/health"})

    def __init__(self, tokens: TokenStore, lockout: Lockout) -> None:
        self.tokens = tokens
        self.lockout = lockout

    async def __call__(self, request: Request, call_next):
        """Let a request in or not: the one place that decides, and the lockout's one witness.

        The lockout records THIS decision: a missing or wrong token is a failure, a good one a
        success, an open path neither. Guessed from status codes instead, any path answering
        below 400 without a token (FastAPI's docs, the 307 for "/health/") cleared a guesser's
        count, and interleaving one made guessing free. A good token without the scope a route
        needs is a 403 from that route, and counts as a success here: it was no guess.
        """
        client = self.client_of(request)
        left = self.lockout.blocked(client)
        if left:
            return ErrorResponse(429, "too many wrong tokens; try again later", "locked",
                                 {"Retry-After": str(int(left) + 1)})
        if request.url.path in self.OPEN_PATHS:
            return await call_next(request)
        presented = self.presented_key(request.headers.get("authorization"),
                                       request.headers.get("x-api-key"))
        holder = self.tokens.verify(presented)
        if holder is None:
            self.lockout.failed(client)
            # The same body whether the key was missing, malformed or wrong.
            return ErrorResponse(401, "invalid or missing API key", "unauthorized",
                                 {"WWW-Authenticate": "Bearer"})
        self.lockout.succeeded(client)
        request.state.holder = holder
        return await call_next(request)

    @staticmethod
    def forbidden(request: Request) -> Optional[ErrorResponse]:
        """A 403 for a token that may use the server but not change it; None for an admin."""
        if request.state.holder.admin:
            return None
        return ErrorResponse(403, "this token may use the server but not change it; an admin "
                                  "token can (omnia-infer token issue <name> --admin)",
                             "forbidden")

    @staticmethod
    def client_of(request: Request) -> str:
        """Who is asking, for the lockout.

        Behind ngrok every request arrives from loopback, so the address comes from
        X-Forwarded-For: the LAST hop across ALL such headers. ngrok forwards the client's own
        header untouched and adds its own as a SECOND header — earlier hops are whatever the
        client chose to send, and keying on them would let a guesser dodge the lockout by sending
        a new one each time.
        """
        hops = [h.strip() for v in request.headers.getlist("x-forwarded-for")
                for h in v.split(",")]
        hops = [h for h in hops if h]
        if hops:
            return hops[-1]
        return request.client.host if request.client else "unknown"

    @staticmethod
    def presented_key(authorization: str | None, x_api_key: str | None) -> str:
        """Pull the key out of whichever header the client used.

        ``Authorization: Bearer …`` is what an OpenAI-compatible client sends, which is the whole
        point: Omnia's existing provider already puts its configured api_key there, so no add-on
        code changes to authenticate. ``X-API-Key`` is accepted too for hand-testing with curl.
        """
        if authorization:
            # split on ANY run of whitespace, after stripping: a header is allowed more than one
            # space after the scheme, and a client that adds one should not be told its key is
            # wrong — the least useful possible error message.
            parts = authorization.strip().split(None, 1)
            if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
                return parts[1].strip()
        return (x_api_key or "").strip()
