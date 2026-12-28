"""Who may call what, and how a refusal looks.

    access.py   AccessGuard (the one middleware), ClientAddress, SocketGuard (its checks on a
                WebSocket's handshake, 1.5)
    scopes.py   ScopePolicy: (method, route) -> Permission, one table
    limits.py   Lockout, CappedBody, MAX_BODY_BYTES: HTTP-time limits
    errors.py   ErrorHandlers, ErrorResponse: every ``InferFailure`` -> one body shape
"""

from omnia_infer.gateway.api.policy.access import AccessGuard, ClientAddress, SocketGuard
from omnia_infer.gateway.api.policy.errors import ErrorHandlers, ErrorResponse
from omnia_infer.gateway.api.policy.limits import MAX_BODY_BYTES, CappedBody, Lockout
from omnia_infer.gateway.api.policy.scopes import ScopePolicy

__all__ = ["MAX_BODY_BYTES", "AccessGuard", "CappedBody", "ClientAddress", "ErrorHandlers",
           "ErrorResponse", "Lockout", "ScopePolicy", "SocketGuard"]
