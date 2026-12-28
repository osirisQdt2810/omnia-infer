"""``Container`` really wires a home into a serving ``FastAPI`` app: every router, the error
model, and the access guard, not just the pieces in isolation their own unit tests already
cover."""

from __future__ import annotations

import types
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from omnia_infer.bootstrap.app import ApiApp
from omnia_infer.bootstrap.container import Container
from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.errors import ConfigError
from omnia_infer.core.home import HomeLayout


def _app(tmp_path):
    return ApiApp(Container(tmp_path)).build()


def test_health_needs_no_token_and_says_the_version(tmp_path):
    import omnia_infer

    with TestClient(_app(tmp_path)) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": omnia_infer.__version__}


def test_the_openapi_schema_builds_for_every_wired_router(tmp_path):
    """Every route's dependant must resolve (the FastAPI/pydantic failure mode this guards
    against: a ``Request``-typed parameter whose import lives only under ``TYPE_CHECKING``,
    which builds the app but blows up generating its schema)."""
    with TestClient(_app(tmp_path)) as client:
        response = client.get("/openapi.json")
    assert response.status_code == 200
    paths = response.json()["paths"]
    for route in ("/health", "/v1/chat/completions", "/v1/models", "/admin/machine",
                  "/admin/models", "/admin/models/{model_id}/fetch", "/admin/jobs",
                  "/admin/settings", "/admin/status"):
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

    with caplog.at_level(logging.WARNING, logger="omnia_infer.bootstrap.container"):
        Container(tmp_path, model_filter_raw="text:qwen3-1.7b-q4_k_m text:totally-bogus-*")

    warnings = [r.getMessage() for r in caplog.records]
    assert any("totally-bogus-*" in w for w in warnings)
    assert not any("qwen3-1.7b-q4_k_m" in w for w in warnings)


@pytest.mark.parametrize("config", [
    '[replicas."viet-tts"]\nmax = 1\n', '[engines.viet_tts]\nvoice = "cdteam"\n',
    '[catalog]\nmodels = "text:*, viet-tts@cpu"\n', '[backends]\n"tts.cpu" = ["viet_tts"]\n'])
def test_a_config_that_names_what_is_gone_is_told_what_to_use(tmp_path, caplog, config):
    (tmp_path / "config.toml").write_text(config, encoding="utf-8")
    Container(tmp_path)
    (said,) = [r.getMessage() for r in caplog.records if "config.toml names" in r.getMessage()]
    assert "is gone since 1.8" in said and "vieneu-tts-v3-turbo" in said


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


def test_refresh_environment_points_an_older_env_at_this_versions_worker_package(tmp_path):
    """An env prepared by 0.6.x keeps a ``.pth`` naming 0.6.x's worker package, where the worker
    modules have other paths: every model already prepared would fail to start after an upgrade
    unless serve re-points it first."""
    from omnia_infer.engines.launch import EngineEnv

    container = Container(tmp_path)
    env = EngineEnv(container.home.engine_dir("faster_whisper") / "env", container.home.model_cache)
    env.python.parent.mkdir(parents=True)
    env.python.write_text("", encoding="utf-8")
    env.site_dir.mkdir(parents=True)
    pth = env.site_dir / "omnia_infer_worker.pth"
    pth.write_text(str(tmp_path / "runtime" / "worker-pkg" / "0.6.4"), encoding="utf-8")
    container.install_record.mark_installed("faster_whisper", "cpu", "sha", "0.6.4")
    container.install_record.adopt("llamacpp", ("gpu",), "0.6.4")  # a binary: no venv to touch

    container.refresh_environment()

    package = tmp_path / "runtime" / "worker-pkg" / container.version
    assert pth.read_text(encoding="utf-8") == str(package)
    for needed in ("engines/worker/__main__.py", "core/file_names.py", "core/multipart_form.py",
                   "engines/stt/backends/faster_whisper/worker/recogniser.py"):
        assert (package / "omnia_infer" / needed).is_file()
    before = pth.stat().st_mtime_ns
    container.refresh_environment()
    assert pth.stat().st_mtime_ns == before  # idempotent: nothing rewritten the second time


def test_a_mac_that_prepared_page_reading_before_it_was_two_engines_prepares_nothing(
        tmp_path, monkeypatch, caplog):
    """1.6 to 1.7.2 kept Apple's Vision inside ``rapidocr``: its environment there holds both. The
    first start of a later version reads on with Vision, in that environment."""
    from omnia_infer.core.devices.compatibility.environment import (
        Environment,
        MemoryModel,
        Platform,
    )
    from omnia_infer.engines.launch import EngineEnv
    from omnia_infer.engines.registry import ENGINES
    from omnia_infer.library.install import engine as engine_module

    monkeypatch.delenv("OMNIA_INFER_OCR_READER", raising=False)
    monkeypatch.setattr(Environment, "from_report", classmethod(lambda cls, report, **_: cls(
        Platform("macos", "arm64", "metal"), MemoryModel("unified", 16384))))
    monkeypatch.setattr(engine_module.subprocess, "run", lambda *_a, **_k: types.SimpleNamespace(
        returncode=0, stderr=""))
    container = Container(tmp_path)
    old = EngineEnv(container.home.engine_dir("rapidocr") / "env", container.home.model_cache)
    old.python.parent.mkdir(parents=True)
    old.python.write_text("", encoding="utf-8")
    old.site_dir.mkdir(parents=True)
    container.install_record.mark_installed(
        "rapidocr", "cpu", ENGINES.get("apple_vision").was_part_of["rapidocr"][0], "1.7.2")
    model = container.catalog.get("pp-ocrv6-small")
    container.model_library.mark_weights(
        model.id, present=True, weights_mib=31, weights_dir=container.home.model_dir("ocr",
                                                                                     model.id))

    container.refresh_environment()

    state = container.installed_models.state(model, Mode.CPU)
    assert (state.variant.engine, state.env, state.usable) == ("apple_vision", "prepared", True)
    env = EngineEnv(container.home.engine_dir("apple_vision") / "env", container.home.model_cache)
    assert env.python.is_file()
    package = (env.site_dir / "omnia_infer_worker.pth").read_text(encoding="utf-8")
    assert Path(package).name == container.version
    assert "apple_vision is an engine of its own now, in the environment rapidocr had" \
        in caplog.text


def test_max_gpus_max_offload_and_the_load_wait_reach_the_model_manager(tmp_path, monkeypatch):
    (tmp_path / "config.toml").write_text(
        "[devices]\nmax_gpus = 2\nmax_offload = 0.1\n\n[queue]\nload_wait_seconds = 45\n",
        encoding="utf-8")
    monkeypatch.setenv("OMNIA_INFER_MAX_GPUS", "3")
    manager = Container(tmp_path).model_manager
    placement = next(iter(manager._placements.values()))
    assert (placement.max_gpus, placement.max_offload) == (3, 0.1)
    assert manager.load_wait_seconds == 45.0


def test_a_leftover_selection_table_is_ignored(tmp_path):
    (tmp_path / "config.toml").write_text(
        '[selection]\ntext = { model = "qwen3-1.7b-q4_k_m", mode = "cpu" }\n',
        encoding="utf-8")
    container = Container(tmp_path)
    container.register_hand_models()
    assert container.model_manager.engines_in_use() == frozenset()


def test_serving_and_the_gateway_record_into_the_one_registry_metrics_renders(tmp_path):
    container = Container(tmp_path)
    assert container.serving_metrics.registry is container.metrics
    assert container.gateway_metrics.registry is container.metrics
    assert container.pipeline.metrics is container.gateway_metrics
    text = container.metrics.render()
    assert "omnia_infer_queue_wait_seconds" in text and "omnia_infer_requests_total" in text
    assert "omnia_infer_requests_in_flight" in text


def test_a_bad_replicas_table_stops_serving_before_it_starts(tmp_path):
    config = HomeLayout(tmp_path).config_file
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text('[replicas."qwen"]\nmax = 0\n', encoding="utf-8")
    with pytest.raises(ConfigError, match=r'\[replicas."qwen"\] max'):
        Container(tmp_path).check_context()
