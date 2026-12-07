"""``Container`` really wires a home into a serving ``FastAPI`` app: every router, the error
model, and the access guard, not just the pieces in isolation their own unit tests already
cover."""

from __future__ import annotations

from fastapi.testclient import TestClient

from omnia_infer.server.api import ApiApp
from omnia_infer.server.bootstrap.container import Container


def _app(tmp_path):
    return ApiApp(Container(tmp_path)).build()


def test_health_needs_no_token(tmp_path):
    with TestClient(_app(tmp_path)) as client:
        response = client.get("/health")
    assert response.status_code == 200 and response.json() == {"ok": True}


def test_the_openapi_schema_builds_for_every_wired_router(tmp_path):
    """Every route's dependant must resolve (the FastAPI/pydantic failure mode this guards
    against: a ``Request``-typed parameter whose import lives only under ``TYPE_CHECKING``,
    which builds the app but blows up generating its schema)."""
    with TestClient(_app(tmp_path)) as client:
        response = client.get("/openapi.json")
    assert response.status_code == 200
    paths = response.json()["paths"]
    for route in ("/health", "/v1/chat/completions", "/v1/models", "/admin/machine",
                  "/admin/models", "/admin/selection", "/admin/jobs", "/admin/settings",
                  "/admin/status"):
        assert route in paths, f"{route} missing from the OpenAPI schema"


def test_an_admin_route_without_a_token_is_refused(tmp_path):
    with TestClient(_app(tmp_path)) as client:
        response = client.get("/v1/models")
    assert response.status_code == 401
    body = response.json()["error"]
    assert body["code"] == "unauthorized"


def test_every_model_manager_probe_is_a_real_device_probe(tmp_path):
    """``ModelManager`` must hold a real ``cpu`` probe (not the old constructor-time crash this
    guards against: ``DEVICE_PROBES.get("cpu")`` raising before the platforms package has run
    its registration)."""
    container = Container(tmp_path)
    assert "cpu" in container.model_manager.probes


def test_admin_settings_refuses_an_out_of_range_idle_timeout(tmp_path):
    container = Container(tmp_path)
    token = container.tokens.issue("t")
    with TestClient(ApiApp(container).build()) as client:
        response = client.put("/admin/settings", headers={"Authorization": f"Bearer {token}"},
                              json={"idle": {"minutes": 1500}, "queue": {}})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "bad_request"


def test_admin_stop_refuses_an_unknown_device(tmp_path):
    container = Container(tmp_path)
    token = container.tokens.issue("t")  # /admin/stop stays any token, 0.5's own rule
    with TestClient(ApiApp(container).build()) as client:
        response = client.post("/admin/stop", headers={"Authorization": f"Bearer {token}"},
                               json={"device": "nvidia"})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "bad_request"


def test_the_filter_warning_names_only_the_pattern_that_matches_nothing(tmp_path, caplog):
    """Two patterns, one real and one bogus: only the bogus one is ever warned about — a blunt
    "the whole filter matches nothing" check would have missed this (the real pattern makes
    `any(... offered ...)` short-circuit before the bogus one is even tried)."""
    import logging

    with caplog.at_level(logging.WARNING, logger="omnia_infer.server.bootstrap.container"):
        Container(tmp_path, model_filter_raw="text:qwen3-1.7b-q4_k_m text:totally-bogus-*")

    warnings = [r.getMessage() for r in caplog.records]
    assert any("totally-bogus-*" in w for w in warnings)
    assert not any("qwen3-1.7b-q4_k_m" in w for w in warnings)


def test_diagnostics_needs_an_admin_token(tmp_path):
    container = Container(tmp_path)
    use_only = container.tokens.issue("u")
    admin = container.tokens.issue("a", admin=True)
    with TestClient(ApiApp(container).build()) as client:
        refused = client.get("/admin/models", params={"diagnostics": "true"},
                             headers={"Authorization": f"Bearer {use_only}"})
        allowed = client.get("/admin/models", params={"diagnostics": "true"},
                             headers={"Authorization": f"Bearer {admin}"})
    assert refused.status_code == 403 and refused.json()["error"]["code"] == "forbidden"
    assert allowed.status_code == 200
