"""``ScopePolicy``: every route's permission (D22), and that ``use``/``admin`` reach exactly the
routes they reached in 0.15."""

from __future__ import annotations

import pytest

from omnia_infer.core.home.tokens import GRANTS, Permission
from omnia_infer.gateway.api.app import permissions
from omnia_infer.gateway.api.policy.scopes import ScopePolicy

TABLE = [
    ("POST", "/v1/chat/completions", Permission.INFER_TEXT),
    ("POST", "/v1/completions", Permission.INFER_TEXT),
    ("POST", "/v1/something/new", Permission.INFER_TEXT),
    ("POST", "/v1/embeddings", Permission.INFER_EMBEDDINGS),
    ("POST", "/v1/audio/transcriptions", Permission.INFER_AUDIO),
    ("POST", "/v1/audio/speech", Permission.INFER_AUDIO),
    ("POST", "/v1/images/generations", Permission.INFER_IMAGE),
    ("POST", "/v1/ocr", Permission.INFER_OCR),
    ("GET", "/v1/models", Permission.MODELS_READ),
    ("GET", "/v1/audio/voices", Permission.MODELS_READ),
    ("GET", "/admin/status", Permission.MODELS_READ),
    ("GET", "/admin/models/qwen", Permission.MODELS_READ),
    ("GET", "/metrics", Permission.MODELS_READ),
    ("PUT", "/admin/settings", Permission.MODELS_OPERATE),
    ("POST", "/admin/warm", Permission.MODELS_OPERATE),
    ("POST", "/admin/stop", Permission.MODELS_OPERATE),
    ("POST", "/admin/models/qwen/prepare", Permission.MODELS_MANAGE),
    ("POST", "/admin/models/qwen/fetch", Permission.MODELS_MANAGE),
    ("DELETE", "/admin/models/qwen", Permission.MODELS_MANAGE),
    ("DELETE", "/admin/jobs/7", Permission.MODELS_MANAGE),
    ("GET", "/admin/nodes", Permission.CLUSTER_ADMIN),
    ("GET", "/admin/routes", Permission.CLUSTER_ADMIN),
    ("GET", "/admin/tenants", Permission.CLUSTER_ADMIN),
    ("GET", "/admin/tenants/team-a", Permission.CLUSTER_ADMIN),
    ("PUT", "/admin/tenants/team-a", Permission.CLUSTER_ADMIN),
    ("DELETE", "/admin/tenants/team-a", Permission.CLUSTER_ADMIN),
    ("WEBSOCKET", "/v1/audio/stream", Permission.INFER_AUDIO),
    ("WEBSOCKET", "/v1/audio/activity", Permission.INFER_AUDIO),
    ("WEBSOCKET", "/v1/other", Permission.CLUSTER_ADMIN),
    ("PATCH", "/v1/chat/completions", Permission.CLUSTER_ADMIN),
    ("POST", "/admin/unknown", Permission.CLUSTER_ADMIN),
]

#: 0.15's table: what ``use`` could reach; anything else needed ``admin``.
USE_IN_0_15 = {("GET", "/v1/*"), ("POST", "/v1/*"), ("GET", "/admin/*"), ("GET", "/metrics"),
               ("PUT", "/admin/settings"), ("POST", "/admin/warm"), ("POST", "/admin/stop")}
#: What ``use`` reaches that 0.15 did not have: the live audio sockets (1.5, 1.7), audio requests.
USE_SINCE = {("WEBSOCKET", "/v1/audio/stream"), ("WEBSOCKET", "/v1/audio/activity")}


@pytest.mark.parametrize(("method", "path", "permission"), TABLE)
def test_every_route_needs_its_permission(method, path, permission):
    assert permissions().scope_for(method, path) is permission


@pytest.mark.parametrize(("method", "path", "permission"), TABLE)
def test_use_reaches_exactly_what_it_reached_in_0_15(method, path, permission):
    was_use = any(m == method and ScopePolicy._matches(p, path)
                  for m, p in USE_IN_0_15 | USE_SINCE) \
        and path not in ("/admin/nodes", "/admin/routes") \
        and not path.startswith("/admin/tenants") \
        and not (method == "DELETE" or path.endswith(("/prepare", "/fetch")))
    assert (permission in GRANTS["use"]) == was_use
    assert permission in GRANTS["admin"]
