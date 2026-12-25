"""``ScopePolicy``: ``(method, route) -> Permission`` — one table (§2.8, D22).

Checked in order; a later, more specific row overrides an earlier, more general one for the
same request. An unmatched route needs ``cluster.admin`` (fails closed): a new route added here
without an entry would otherwise be reachable by any token. ``use`` grants every permission
its 0.15 rows named ``use``, and ``admin`` all of them, so an old token can do exactly what it
could.
"""

from __future__ import annotations

from typing import Optional

from omnia_infer.server.services.tenancy.tokens import Permission

#: ``(method, pattern, permission)``. ``*`` matches exactly one path segment; a pattern ending
#: in ``/*`` matches that segment and everything after it.
_TABLE: tuple[tuple[str, str, Permission], ...] = (
    ("GET", "/v1/*", Permission.MODELS_READ),
    ("POST", "/v1/*", Permission.INFER_TEXT),
    ("POST", "/v1/embeddings", Permission.INFER_EMBEDDINGS),
    ("POST", "/v1/audio/*", Permission.INFER_AUDIO),
    ("POST", "/v1/images/*", Permission.INFER_IMAGE),
    ("POST", "/v1/ocr", Permission.INFER_OCR),             # text read off a page (1.6)
    # A WebSocket's handshake (1.5): checked by SocketGuard under this method.
    ("WEBSOCKET", "/v1/audio/stream", Permission.INFER_AUDIO),
    ("WEBSOCKET", "/v1/audio/activity", Permission.INFER_AUDIO),    # speech or not (1.7)
    ("GET", "/admin/*", Permission.MODELS_READ),
    ("GET", "/admin/nodes", Permission.CLUSTER_ADMIN),    # a cluster's machines
    ("GET", "/admin/routes", Permission.CLUSTER_ADMIN),   # the route table
    ("POST", "/admin/gateway/recycle", Permission.CLUSTER_ADMIN),  # the gateway workers
    ("GET", "/admin/tenants/*", Permission.CLUSTER_ADMIN),  # who shares the server, and usage
    ("PUT", "/admin/tenants/*", Permission.CLUSTER_ADMIN),
    ("DELETE", "/admin/tenants/*", Permission.CLUSTER_ADMIN),
    ("GET", "/metrics", Permission.MODELS_READ),          # what /admin/status shows, as counts
    ("PUT", "/admin/settings", Permission.MODELS_OPERATE),  # idle/queue settings
    ("POST", "/admin/warm", Permission.MODELS_OPERATE),
    ("POST", "/admin/stop", Permission.MODELS_OPERATE),
    ("POST", "/admin/models/*/prepare", Permission.MODELS_MANAGE),
    ("POST", "/admin/models/*/fetch", Permission.MODELS_MANAGE),
    ("DELETE", "/admin/models/*", Permission.MODELS_MANAGE),
    ("DELETE", "/admin/jobs/*", Permission.MODELS_MANAGE),
)


class ScopePolicy:
    @classmethod
    def scope_for(cls, method: str, path: str) -> Permission:
        matched: Optional[Permission] = None
        for row_method, pattern, permission in _TABLE:
            if row_method == method.upper() and cls._matches(pattern, path):
                matched = permission
        return matched if matched is not None else Permission.CLUSTER_ADMIN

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
