"""``ClientAddress``: who is asking, for the lockout (moved out of the guard, §2.2)."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fastapi import Request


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
