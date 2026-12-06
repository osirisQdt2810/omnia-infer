"""Who may call what.

    access_guard.py    AccessGuard: the one middleware (token, lockout); unchanged rules
    scope_policy.py    ScopePolicy: (method, route) -> Scope.USE | Scope.ADMIN, one table
    client_address.py  ClientAddress: last X-Forwarded-For hop (moved from the guard)
"""

from omnia_infer.api.security.access_guard import AccessGuard
from omnia_infer.api.security.client_address import ClientAddress
from omnia_infer.api.security.scope_policy import ScopePolicy

__all__ = ["AccessGuard", "ClientAddress", "ScopePolicy"]
