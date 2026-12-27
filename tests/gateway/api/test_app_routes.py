"""A contract test per route, driven by the REAL OpenAPI schema (not a hand-kept list, so a
route added later is covered the day it lands): every route but the few named open ones refuses
a request with no token, in the one error shape every route shares."""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from omnia_infer.bootstrap.app import ApiApp
from omnia_infer.bootstrap.container import Container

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
                     "/admin/models/{model_id}/fetch", "/admin/settings", "/admin/stop"):
        assert expected in paths
    for removed in ("/capabilities", "/setup", "/setup/job", "/status", "/settings", "/warm",
                    "/stop"):
        assert removed not in paths, f"0.5's {removed} is gone in 0.7"
    assert "/admin/selection" not in paths, "0.7's selection is gone in 0.8"


def test_no_answer_to_a_request_it_cannot_read_names_a_file_of_the_server(schema):
    client, container, spec = schema
    head = {"Authorization": f"Bearer {container.tokens.issue('bad-asker', admin=True)}"}
    a_path = re.compile(r'File "|/src/|/site-packages/|\.py\b|[A-Z]:\\\\|'
                        + re.escape(str(Path.home())))
    told, refused = [], 0
    for path, method in _routes(spec):
        if path == "/admin/stop":
            continue
        named = [p["name"] for p in spec["paths"][path][method.lower()].get("parameters", [])
                 if p["in"] == "query"]
        for asked in ({"params": dict.fromkeys(named, "é??")}, {"content": b"{"},
                      {"content": b"[1]"}, {}):
            if "content" in asked:
                asked = {**asked, "headers": {**head, "Content-Type": "application/json"}}
            answer = client.request(method, re.sub(r"\{\w+\}", "x", path),
                                    **{"headers": head, **asked})
            refused += answer.status_code == 400
            if a_path.search(answer.text):
                told.append(f"{method} {path}: {answer.text[:300]}")
    assert told == [] and refused > 30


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


def _token(container, name: str, *, admin: bool = False) -> str:
    container.lockout._failures.clear()
    container.lockout._blocked_until.clear()
    return container.tokens.issue(name, admin=admin)


def _bearer(token: str, **headers: str) -> dict:
    return {"Authorization": f"Bearer {token}", **headers}


@pytest.mark.parametrize("path, body", [
    ("/v1/chat/completions", {"model": "bogus", "messages": [{"role": "user", "content": "hi"}]}),
    ("/v1/completions", {"model": "bogus", "prompt": "hi"}),
    ("/v1/embeddings", {"model": "bogus", "input": "hi"}),
    ("/v1/audio/speech", {"model": "bogus", "input": "hi"}),
    ("/v1/images/generations", {"model": "bogus", "prompt": "hi"}),
])
def test_a_model_nothing_pinned_knows_answers_400_unknown_model(schema, path, body):
    """On every route that resolves a model, never a bare 500."""
    client, container, _spec = schema
    token = _token(container, f"unknown-model-{path}")
    response = client.post(path, headers=_bearer(token), json=body)
    assert response.status_code == 400, response.text
    assert response.json()["error"]["code"] == "unknown_model"


def test_audio_transcriptions_with_an_unknown_model_answers_400_unknown_model(schema):
    """Same contract, through a multipart body (``MultipartForm`` reads ``model`` from its
    fields, not the JSON path the other routes take)."""
    client, container, _spec = schema
    token = _token(container, "unknown-model-stt")
    response = client.post("/v1/audio/transcriptions", headers=_bearer(token),
                           data={"model": "bogus"},
                           files={"file": ("a.wav", b"RIFF....WAVE", "audio/wav")})
    assert response.status_code == 400, response.text
    assert response.json()["error"]["code"] == "unknown_model"


def test_ocr_with_an_unknown_model_answers_400_unknown_model(schema):
    """1.6: ``POST /v1/ocr`` is a multipart form too; its ``model`` is read from its fields."""
    client, container, _spec = schema
    token = _token(container, "unknown-model-ocr")
    response = client.post("/v1/ocr", headers=_bearer(token), data={"model": "bogus"},
                           files={"file": ("page.png", b"\x89PNG....", "image/png")})
    assert response.status_code == 400, response.text
    assert response.json()["error"]["code"] == "unknown_model"


def test_a_known_model_not_installed_in_the_mode_asked_is_404_model_not_installed(schema):
    client, container, _spec = schema
    token = _token(container, "not-installed")
    response = client.post("/v1/chat/completions",
                           headers=_bearer(token, **{"X-Omnia-Mode": "cpu"}),
                           json={"model": "qwen3-1.7b-q4_k_m",
                                 "messages": [{"role": "user", "content": "hi"}]})
    assert response.status_code in (404, 409), response.text
    assert response.json()["error"]["code"] in ("model_not_installed", "model_not_prepared")
    assert response.json()["error"]["model"] == "qwen3-1.7b-q4_k_m"


def test_an_invalid_mode_header_is_400(schema):
    client, container, _spec = schema
    token = _token(container, "bad-mode")
    response = client.post("/v1/chat/completions",
                           headers=_bearer(token, **{"X-Omnia-Mode": "tpu"}),
                           json={"model": "qwen3-1.7b-q4_k_m",
                                 "messages": [{"role": "user", "content": "hi"}]})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "bad_request"


def test_the_selection_routes_are_gone(schema):
    client, container, _spec = schema
    use, admin = _token(container, "sel-use"), _token(container, "sel-admin", admin=True)
    assert client.get("/admin/selection", headers=_bearer(use)).status_code == 404
    assert client.put("/admin/selection", headers=_bearer(admin), json={}).status_code == 404


def test_fetch_needs_an_admin_token(schema):
    client, container, _spec = schema
    use = _token(container, "fetch-use")
    response = client.post("/admin/models/qwen3-1.7b-q4_k_m/fetch", headers=_bearer(use),
                           json={"mode": "cpu"})
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "forbidden"


def test_fetch_of_an_unknown_model_is_404_and_an_unprepared_one_409(schema):
    client, container, _spec = schema
    admin = _token(container, "fetch-admin", admin=True)
    missing = client.post("/admin/models/no-such-model/fetch", headers=_bearer(admin),
                          json={"mode": "cpu"})
    assert missing.status_code == 404 and missing.json()["error"]["code"] == "not_found"
    unprepared = client.post("/admin/models/all-minilm-l6-v2/fetch", headers=_bearer(admin),
                             json={"mode": "cpu"})
    assert unprepared.status_code == 409
    assert unprepared.json()["error"]["code"] == "model_not_prepared"


def test_a_use_only_listing_cannot_manage_and_an_admin_one_can(schema):
    client, container, _spec = schema
    use, admin = _token(container, "list-use"), _token(container, "list-admin", admin=True)
    as_use = client.get("/admin/models", headers=_bearer(use)).json()
    as_admin = client.get("/admin/models", headers=_bearer(admin)).json()
    assert as_use["can_manage"] is False and as_use["models"] == []  # nothing installed here
    assert as_admin["can_manage"] is True and as_admin["models"]


def test_a_replicas_argv_is_shown_to_an_admin_token_only(schema, monkeypatch):
    """``/admin/status``: the launch command holds the server's own paths; a ``use`` token gets
    the field, empty."""
    client, container, _spec = schema
    row = {"model": "q", "kind": "text", "mode": "gpu", "running": True, "device": "nvidia:0",
           "replicas": [{"device": "nvidia:0", "port": 41000, "running": True,
                         "argv": ("/home/someone/env/bin/python", "-m", "vllm", "serve")}]}
    monkeypatch.setattr(container.model_manager, "status", lambda: [row])
    use, admin = _token(container, "status-use"), _token(container, "status-admin", admin=True)
    [as_use] = client.get("/admin/status", headers=_bearer(use)).json()["workers"]
    [as_admin] = client.get("/admin/status", headers=_bearer(admin)).json()["workers"]
    assert as_use["replicas"][0]["argv"] == [] and as_use["replicas"][0]["port"] == 41000
    assert as_admin["replicas"][0]["argv"][0] == "/home/someone/env/bin/python"


def test_a_busy_engine_answers_503_engine_busy_with_retry_after(schema, monkeypatch):
    """The whole HTTP path: a model whose only device is taken answers the one error shape
    with ``engine_busy`` and a ``Retry-After`` header, not a 500."""
    from omnia_infer.client.schemas.values import Mode, ModelRef
    from omnia_infer.coordinator.replicas.pool import ReplicaPool
    from tests.helpers import fake_probe, gpu

    client, container, _spec = schema
    ref = ModelRef("busy-model", Mode.GPU)
    monkeypatch.setattr(container.installed_models, "resolve", lambda kind, model, mode: ref)
    manager = container.model_manager
    manager.probes["busy"] = probe = fake_probe([gpu(0, used=20000, busy=True)])
    from omnia_infer.coordinator.placement.placement import Placement

    manager._placements["busy"] = Placement(probe, manager.agent)
    pool = ReplicaPool("busy-model", 15000,
                      launch_factory=lambda port, device, offload: None)
    manager.register(ref, "text", pool, "busy", "vllm")
    container.lockout._failures.clear()
    container.lockout._blocked_until.clear()
    token = container.tokens.issue("busy-check")
    try:
        response = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {token}"},
                               json={"model": "busy-model",
                                     "messages": [{"role": "user", "content": "hi"}]})
    finally:
        manager.unregister(ref)
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "engine_busy"
    assert int(response.headers["Retry-After"]) > 0


class TestMetrics:
    """``GET /metrics``: any valid token, never none (a tunnel's callers all look local)."""

    def test_without_a_token_it_is_401(self, schema):
        client, container, _spec = schema
        container.lockout._failures.clear()
        container.lockout._blocked_until.clear()
        assert client.get("/metrics").status_code == 401

    def test_a_use_token_reads_prometheus_text(self, schema):
        import omnia_infer

        client, container, _spec = schema
        response = client.get("/metrics", headers=_bearer(_token(container, "metrics-use")))
        assert response.status_code == 200
        assert response.headers["content-type"] == "text/plain; version=0.0.4; charset=utf-8"
        assert f'omnia_infer_build_info{{version="{omnia_infer.__version__}"}} 1.0' in (
            response.text)
        assert "# TYPE omnia_infer_requests_total counter" in response.text


def test_audio_score_with_an_unknown_model_answers_400_unknown_model(schema):
    """1.3's ``POST /v1/audio/score`` resolves its model as a transcription does."""
    client, container, _spec = schema
    token = _token(container, "unknown-model-score")
    response = client.post("/v1/audio/score", headers=_bearer(token),
                           data={"model": "bogus", "candidates": ["pounce", "pounds"]},
                           files={"file": ("a.wav", b"RIFF....WAVE", "audio/wav")})
    assert response.status_code == 400, response.text
    assert response.json()["error"]["code"] == "unknown_model"


def test_audio_neighbours_answers_from_the_gateway_s_table(schema):
    """1.3's ``GET /v1/audio/neighbours``: no model, the shipped table."""
    client, container, _spec = schema
    token = _token(container, "neighbours")
    response = client.get("/v1/audio/neighbours", headers=_bearer(token),
                          params={"word": "Pounce", "limit": 3})
    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["word"], body["language"]) == ("pounce", "en")
    assert len(body["neighbours"]) == 3 and "pounds" in body["neighbours"]
    other = client.get("/v1/audio/neighbours", headers=_bearer(token),
                       params={"word": "pounce", "language": "vi"}).json()
    assert other["neighbours"] == []
