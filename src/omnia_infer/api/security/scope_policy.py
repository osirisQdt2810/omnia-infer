"""``ScopePolicy``: ``(method, route) -> Scope.USE | Scope.ADMIN`` — one table (§2.8).

Checked in order; a later, more specific row overrides an earlier, more general one for the
same request. An unmatched route needs ``admin`` (fails closed): a new route added here without
an entry would otherwise be reachable by any token.
"""

from __future__ import annotations

from typing import Optional

from omnia_infer_client.schemas.common import Scope

#: ``(method, pattern, scope)``. ``*`` matches exactly one path segment; a pattern ending in
#: ``/*`` matches that segment and everything after it.
_TABLE: tuple[tuple[str, str, Scope], ...] = (
    ("GET", "/v1/*", Scope.USE),
    ("POST", "/v1/*", Scope.USE),
    ("GET", "/admin/*", Scope.USE),
    ("PUT", "/admin/settings", Scope.USE),       # 0.5's rule: PUT /settings stays any token
    ("POST", "/admin/warm", Scope.USE),
    ("POST", "/admin/stop", Scope.USE),
    ("POST", "/admin/models/*/prepare", Scope.ADMIN),
    ("DELETE", "/admin/models/*", Scope.ADMIN),
    ("PUT", "/admin/selection", Scope.ADMIN),
    ("DELETE", "/admin/jobs/*", Scope.ADMIN),
    # 0.5's aliases (api/legacy/): the same rule as their 0.6 equivalents above.
    ("GET", "/capabilities", Scope.USE),
    ("GET", "/setup", Scope.USE),
    ("PUT", "/setup", Scope.ADMIN),
    ("DELETE", "/setup/job", Scope.ADMIN),
    ("GET", "/status", Scope.USE),
    ("GET", "/settings", Scope.USE),
    ("PUT", "/settings", Scope.USE),              # 0.5's rule: PUT /settings stays any token
    ("POST", "/stop", Scope.USE),
)


class ScopePolicy:
    @classmethod
    def scope_for(cls, method: str, path: str) -> Scope:
        matched: Optional[Scope] = None
        for row_method, pattern, scope in _TABLE:
            if row_method == method.upper() and cls._matches(pattern, path):
                matched = scope
        return matched if matched is not None else Scope.ADMIN

    @staticmethod
    def _matches(pattern: str, path: str) -> bool:
        pattern_parts = [p for p in pattern.split("/") if p]
        path_parts = [p for p in path.split("/") if p]
        if pattern_parts and pattern_parts[-1] == "*":
            pattern_parts = pattern_parts[:-1]
            path_parts = path_parts[:len(pattern_parts)]
        if len(pattern_parts) != len(path_parts):
            return False
        return all(p == "*" or p == q
                  for p, q in zip(pattern_parts, path_parts, strict=True))
