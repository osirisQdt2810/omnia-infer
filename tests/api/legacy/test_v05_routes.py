"""Golden tests for :class:`~omnia_infer.api.legacy.V05Routes`: a 0.3-0.5-pinned Omnia reading
a re-initialised 0.6 server must get bodies its own readers accept.

Shapes and field names below are taken from Omnia's OWN readers (read only, not imported here —
omnia-infer is a standalone package): ``omnia.core.runtime.omnia_infer.report.capabilities``,
``.selection``, ``.setup_job``, and ``omnia.core.providers.endpoints.server_control``
(``/settings``, ``/stop``). Each assertion below names the reader it stands in for.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from omnia_infer.api import ApiApp
from omnia_infer.bootstrap import Container


@pytest.fixture
def server():
    with tempfile.TemporaryDirectory() as d:
        container = Container(Path(d))
        admin = container.tokens.issue("admin", admin=True)
        use_only = container.tokens.issue("use-only")
        app = ApiApp(container).build()
        with TestClient(app) as client:
            yield client, admin, use_only


@pytest.fixture
def server_and_container():
    """Like ``server``, but also hands back the ``Container`` itself — for a test that needs
    to mark a model prepared directly, the same way a real ``prepare`` job would leave it."""
    with tempfile.TemporaryDirectory() as d:
        container = Container(Path(d))
        admin = container.tokens.issue("admin", admin=True)
        app = ApiApp(container).build()
        with TestClient(app) as client:
            yield client, admin, container


def _prepare(container, model_id: str, mode: str) -> None:
    container.model_library.mark_prepared(model_id, mode, "llamacpp")
    container.model_library.mark_weights(model_id, present=True, weights_mib=1)
    # "prepared" (not "update_available") needs the engine's own install_record entry too;
    # env="operator" skips the lock-fingerprint comparison entirely (the same shortcut
    # EnsureEngineStep itself takes for an operator's own binary).
    container.install_record.adopt("llamacpp", (mode,), container.version, env="operator")


def _auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


class TestCapabilities:
    """``ServerCapabilities.parse`` (0.3+)."""

    def test_the_fields_030_reads_are_there(self, server):
        client, admin, _use = server

        body = client.get("/capabilities", headers=_auth(admin)).json()

        assert isinstance(body["version"], str) and body["version"]
        assert body["os"] and body["arch"]
        assert set(body["modes"]) == {"cpu", "gpu"}
        for mode in ("cpu", "gpu"):
            row = body["modes"][mode]
            assert {"supported", "backend", "engine_ready", "reason_code", "reason"} <= set(row)

    def test_a_040_control_is_there_and_reflects_the_tokens_scope(self, server):
        client, admin, use_only = server

        admin_caps = client.get("/capabilities", headers=_auth(admin)).json()
        use_caps = client.get("/capabilities", headers=_auth(use_only)).json()

        assert admin_caps["control"]["can_setup"] is True
        assert use_caps["control"]["can_setup"] is False
        assert use_caps["control"]["reason_code"] == "not_admin"

    def test_control_admin_also_reflects_the_tokens_scope_not_a_hardcoded_true(self, server):
        """The review's own named bug: ``control.admin`` was ``True`` for every token, even a
        use-only one."""
        client, admin, use_only = server

        admin_caps = client.get("/capabilities", headers=_auth(admin)).json()
        use_caps = client.get("/capabilities", headers=_auth(use_only)).json()

        assert admin_caps["control"]["admin"] is True
        assert use_caps["control"]["admin"] is False

    def test_a_050_model_entry_has_every_field_the_reader_reads(self, server_and_container):
        client, admin, container = server_and_container
        _prepare(container, "qwen3-1.7b-q4_k_m", "cpu")

        body = client.get("/capabilities", headers=_auth(admin)).json()
        entry = body["models"]["text"]["cpu"][0]

        assert set(entry) >= {"id", "kind", "size_mb", "needs_mib", "fits", "viable",
                              "recommended", "default", "present", "runs_on", "licence",
                              "language"}

    def test_an_unprepared_model_is_not_listed_at_all(self, server):
        """The review's own named NIT: /capabilities lists prepared models only — picking one
        it lists must never answer model_not_prepared."""
        client, admin, _use = server

        body = client.get("/capabilities", headers=_auth(admin)).json()

        assert body["models"]["text"]["cpu"] == [] and body["kinds"] == []

    def test_a_prepared_model_is_listed_once_it_is(self, server_and_container):
        client, admin, container = server_and_container
        _prepare(container, "qwen3-1.7b-q4_k_m", "cpu")

        body = client.get("/capabilities", headers=_auth(admin)).json()

        assert [m["id"] for m in body["models"]["text"]["cpu"]] == ["qwen3-1.7b-q4_k_m"]
        assert "text" in body["kinds"]

    def test_the_050_selection_choices_shape_is_there(self, server):
        client, admin, _use = server

        body = client.get("/capabilities", headers=_auth(admin)).json()

        assert body["selection"] == {"choices": {}, "on_gpu": []}

    def test_an_unauthenticated_request_is_refused_not_served(self, server):
        client, _admin, _use = server

        assert client.get("/capabilities").status_code == 401


class TestSetup:
    """``SetupJobStatus.parse``/``ServedSelection.parse`` (0.4+)."""

    def test_get_setup_has_selection_and_job(self, server):
        client, admin, _use = server

        body = client.get("/setup", headers=_auth(admin)).json()

        assert "selection" in body and "job" in body
        assert body["selection"] == {"choices": {}, "on_gpu": []}

    def test_put_setup_needs_an_admin_token(self, server):
        client, _admin, use_only = server

        response = client.put("/setup", headers=_auth(use_only),
                              json={"text": {"model": "qwen3-1.7b-q4_k_m", "mode": "cpu"}})

        assert response.status_code == 403
        assert response.json()["error"]["type"] == "forbidden"

    def test_put_setup_on_an_unprepared_model_is_refused_with_0_5s_own_code(self, server):
        """0.6's ``model_not_prepared`` becomes 0.5's ``unsupported_mode`` — an unknown code
        would still be shown (``setup_error_text`` is tolerant), but not in Vietnamese."""
        client, admin, _use = server

        response = client.put("/setup", headers=_auth(admin),
                              json={"text": {"model": "qwen3-1.7b-q4_k_m", "mode": "cpu"},
                                    "load": False})

        assert response.status_code == 409
        assert response.json()["error"]["type"] == "unsupported_mode"

    def test_040_style_bare_ids_with_a_server_wide_mode_are_read(self, server):
        """0.4's ``{"mode": "cpu", "text": "<id>", "stt": ["<id>", ...]}``, with no per-model
        mode: refused the same way as the 0.5 shape, once past parsing — proving it parses."""
        client, admin, _use = server

        response = client.put("/setup", headers=_auth(admin),
                              json={"mode": "cpu", "text": "qwen3-1.7b-q4_k_m", "load": False})

        assert response.status_code == 409  # not 400: the body parsed fine

    def test_a_bare_id_with_no_mode_anywhere_is_a_bad_request(self, server):
        client, admin, _use = server

        response = client.put("/setup", headers=_auth(admin),
                              json={"text": "qwen3-1.7b-q4_k_m"})

        assert response.status_code == 400

    def test_an_unknown_model_id_is_a_400_not_a_crash(self, server):
        client, admin, _use = server

        response = client.put("/setup", headers=_auth(admin),
                              json={"text": {"model": "no-such-model", "mode": "cpu"}})

        assert response.status_code == 400
        assert response.json()["error"]["type"] == "unknown_model"

    def test_cancelling_with_nothing_running_is_no_job(self, server):
        client, admin, _use = server

        response = client.delete("/setup/job", headers=_auth(admin))

        assert response.status_code == 409
        assert response.json()["error"]["type"] == "no_job"

    def test_cancel_needs_an_admin_token(self, server):
        client, _admin, use_only = server

        assert client.delete("/setup/job", headers=_auth(use_only)).status_code == 403


class TestStatusSettingsStop:
    """``ServerControl`` (``/settings``, ``/stop``) and 0.5's own ``/status``."""

    def test_get_settings_has_both_numbers(self, server):
        client, admin, _use = server

        body = client.get("/settings", headers=_auth(admin)).json()

        assert body["idle_timeout_minutes"] == pytest.approx(30.0)
        assert body["default_idle_timeout_minutes"] == pytest.approx(30.0)

    def test_put_settings_is_read_back_the_same_shape(self, server):
        client, admin, use_only = server

        body = client.put("/settings", headers=_auth(admin),
                          json={"idle_timeout_minutes": 5}).json()

        assert body["idle_timeout_minutes"] == pytest.approx(5.0)
        # 0.5's own rule: PUT /settings stays any token, not only admin.
        again = client.put("/settings", headers=_auth(use_only),
                          json={"idle_timeout_minutes": 7, "device": "gpu"}).json()
        assert again["device_idle_timeout_minutes"] == {"gpu": 7.0}

    def test_stop_answers_stopped_true(self, server):
        client, admin, _use = server

        response = client.post("/stop", headers=_auth(admin), json={})

        assert response.status_code == 200 and response.json() == {"stopped": True}

    def test_warm_is_aliased_too(self, server):
        """The review's own named NIT: 0.5 never had /admin/warm's own path."""
        client, admin, _use = server

        response = client.post("/warm", headers=_auth(admin), json={})

        assert response.status_code == 202 and response.json() == {"warming": []}

    def test_put_settings_refuses_an_out_of_range_idle_timeout(self, server):
        """A use-only key's own denial of service otherwise: 0 stops every model at the next
        idle check (PUT /settings stays any token, 0.5's own rule)."""
        client, _admin, use_only = server

        response = client.put("/settings", headers=_auth(use_only),
                              json={"idle_timeout_minutes": 0})

        assert response.status_code == 400
        assert response.json()["error"]["code"] == "bad_request"

    def test_stop_refuses_an_unknown_device(self, server):
        client, admin, _use = server

        response = client.post("/stop", headers=_auth(admin), json={"device": "nvidia"})

        assert response.status_code == 400
        assert response.json()["error"]["code"] == "bad_request"

    def test_status_has_the_030_shape(self, server):
        client, admin, _use = server

        body = client.get("/status", headers=_auth(admin)).json()

        assert set(body) >= {"models", "devices", "idle_timeout_minutes", "gpu", "time"}
        assert set(body["gpu"]) == {"models", "running", "idle_timeout_minutes"}
