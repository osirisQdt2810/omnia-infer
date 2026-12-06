"""A contract test per route, driven by the REAL OpenAPI schema (not a hand-kept list, so a
route added later is covered the day it lands): every route but the few named open ones refuses
a request with no token, in the one error shape every route shares."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from omnia_infer.api import ApiApp
from omnia_infer.bootstrap import Container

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
                     "/admin/selection", "/capabilities", "/setup", "/settings", "/stop"):
        assert expected in paths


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
