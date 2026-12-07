"""A contract test per route, driven by the REAL OpenAPI schema (not a hand-kept list, so a
route added later is covered the day it lands): every route but the few named open ones refuses
a request with no token, in the one error shape every route shares."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from omnia_infer.server.api import ApiApp
from omnia_infer.server.bootstrap.container import Container

#: Reachable with no token at all (``AccessGuard.OPEN_PATHS``).
_OPEN = frozenset({"/health", "/openapi.json", "/docs"})
_METHODS = frozenset({"get", "post", "put", "delete", "patch"})


@pytest.fixture(scope="module")
def schema():
    with tempfile.TemporaryDirectory() as d:
        container = Container(Path(d))
        app = ApiApp(container).build()
        with TestClient(app) as client:
            yield client, container, client.get("/openapi.json").json()


def _routes(spec):
    for path, operations in spec["paths"].items():
        for method in operations:
            if method.lower() in _METHODS and path not in _OPEN:
                yield path, method.upper()


def test_the_schema_itself_lists_every_router(schema):
    _client, _container, spec = schema
    paths = set(spec["paths"])
    for expected in ("/v1/chat/completions", "/v1/models", "/admin/machine", "/admin/models",
                     "/admin/selection", "/admin/settings", "/admin/stop"):
        assert expected in paths
    for removed in ("/capabilities", "/setup", "/setup/job", "/status", "/settings", "/warm",
                    "/stop"):
        assert removed not in paths, f"0.5's {removed} is gone in 0.7"


class TestEveryRouteButTheOpenOnesNeedsAToken:
    def test_each_one_answers_401_with_the_one_error_shape(self, schema):
        client, container, spec = schema
        checked = []
        for path, method in _routes(spec):
            # Each route is its own client as far as the lockout is concerned: this is a
            # contract test for EVERY route, not a script guessing tokens against one.
            container.lockout._failures.clear()
            container.lockout._blocked_until.clear()
            response = client.request(method, path, json={} if method != "GET" else None)
            assert response.status_code == 401, f"{method} {path} answered {response.status_code}"
            body = response.json()
            assert set(body["error"]) >= {"message", "type", "code", "param"}
            assert body["error"]["code"] == "unauthorized"
            checked.append((method, path))
        assert len(checked) >= 15  # every router is wired in, not just a couple of routes


@pytest.mark.parametrize("method, path", [("GET", "/capabilities"), ("PUT", "/setup"),
                                          ("GET", "/status"), ("PUT", "/settings"),
                                          ("POST", "/stop"), ("POST", "/warm")])
def test_a_removed_05_route_fails_closed(schema, method, path):
    """0.7 dropped 0.5's aliases: with no scope row left, the route needs ``admin`` (403 for a
    use token) and, for an admin token, simply is not there (404)."""
    client, container, _spec = schema
    container.lockout._failures.clear()
    container.lockout._blocked_until.clear()
    use = container.tokens.issue(f"use-{method}-{path}")
    admin = container.tokens.issue(f"admin-{method}-{path}", admin=True)
    as_use = client.request(method, path, headers={"Authorization": f"Bearer {use}"})
    as_admin = client.request(method, path, headers={"Authorization": f"Bearer {admin}"})
    assert as_use.status_code == 403
    assert as_admin.status_code == 404


def test_a_busy_engine_answers_503_engine_busy_with_retry_after(schema):
    """The whole HTTP path: a served model whose only device is taken answers the one error
    shape with ``engine_busy`` and a ``Retry-After`` header, not a 500."""
    from omnia_infer.inference.serving.replicas.pool import WorkerPool
    from tests.helpers import fake_probe, gpu

    client, container, _spec = schema
    manager = container.model_manager
    manager.probes["busy"] = probe = fake_probe([gpu(0, used=20000, busy=True)])
    from omnia_infer.inference.serving.scheduling.placement import Placement

    manager._placements["busy"] = Placement(probe)
    pool = WorkerPool("busy-model", 15000, container.home.logs_dir,
                      launch_factory=lambda port, device: None)
    manager.register("busy-model", "text", pool, "busy", True, "vllm")
    container.lockout._failures.clear()
    container.lockout._blocked_until.clear()
    token = container.tokens.issue("busy-check")
    try:
        response = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {token}"},
                               json={"model": "busy-model",
                                     "messages": [{"role": "user", "content": "hi"}]})
    finally:
        manager.unregister("busy-model")
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "engine_busy"
    assert int(response.headers["Retry-After"]) > 0
