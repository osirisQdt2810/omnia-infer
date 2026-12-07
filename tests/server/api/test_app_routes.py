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


def _register_a_model(container, model_id: str, kind: str):
    """A minimal served model of ``kind``, registered directly on the real
    ``container.model_manager`` (the ``test_a_busy_engine_...`` test's own pattern): enough for
    ``ModelManager.route()`` to have a served list to compare a bogus request's ``model``
    against, so it raises ``ModelNotServed`` instead of answering "nothing of this kind yet"."""
    from omnia_infer.inference.serving.replicas.pool import WorkerPool

    pool = WorkerPool(model_id, 0, container.home.logs_dir,
                      launch_factory=lambda port, device: None)
    container.model_manager.register(model_id, kind, pool, "cpu", False, "test-engine")


def _token(container, name: str) -> str:
    container.lockout._failures.clear()
    container.lockout._blocked_until.clear()
    return container.tokens.issue(name)


@pytest.mark.parametrize("path, kind, served_model, body", [
    ("/v1/chat/completions", "text", "known-chat", {"model": "bogus",
                                                     "messages": [{"role": "user", "content": "hi"}]}),
    ("/v1/completions", "text", "known-completions", {"model": "bogus", "prompt": "hi"}),
    ("/v1/embeddings", "embeddings", "known-embed", {"model": "bogus", "input": "hi"}),
    ("/v1/audio/speech", "tts", "known-tts", {"model": "bogus", "input": "hi"}),
    ("/v1/images/generations", "image", "known-image", {"model": "bogus", "prompt": "hi"}),
])
def test_an_unknown_model_answers_404_model_not_served(schema, path, kind, served_model, body):
    """The bug this guards against: ``ModelNotServed`` (a bare ``LookupError``) escaping
    ``InferenceService.call()`` uncaught, so a request naming a model this server does not
    serve answered a bare 500 instead of the one error model's ``model_not_served`` (404) — on
    every route that resolves a model, not only ``/v1/audio/speech`` where it was first seen."""
    client, container, _spec = schema
    _register_a_model(container, served_model, kind)
    token = _token(container, f"unknown-model-{served_model}")
    try:
        response = client.post(path, headers={"Authorization": f"Bearer {token}"}, json=body)
    finally:
        container.model_manager.unregister(served_model)
    assert response.status_code == 404, response.text
    assert response.json()["error"]["code"] == "model_not_served"


def test_audio_transcriptions_with_an_unknown_model_answers_404_model_not_served(schema):
    """Same contract, through a multipart body (``MultipartForm`` reads ``model`` from its
    fields, not the JSON path the other routes take)."""
    client, container, _spec = schema
    _register_a_model(container, "known-stt", "stt")
    token = _token(container, "unknown-model-stt")
    try:
        response = client.post(
            "/v1/audio/transcriptions", headers={"Authorization": f"Bearer {token}"},
            data={"model": "bogus"}, files={"file": ("a.wav", b"RIFF....WAVE", "audio/wav")})
    finally:
        container.model_manager.unregister("known-stt")
    assert response.status_code == 404, response.text
    assert response.json()["error"]["code"] == "model_not_served"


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
