"""``ServerRunner``'s own guards: a taken port, or a home another gateway already holds, are
refused before anything (uvicorn, a model) is started. The serving loop itself is not run
here — that is what ``test_container.py``'s ``TestClient`` already proves builds correctly."""

from __future__ import annotations

import socket

import pytest

from omnia_infer.core.errors import ConfigError
from omnia_infer.core.home import LOG_FORMAT_ENV, HomeLock
from omnia_infer.core.telemetry import LogSetup
from omnia_infer.server.bootstrap.container import Container
from omnia_infer.server.bootstrap.runner import HOME_IN_USE, PORT_IN_USE, ServerRunner
from tests.helpers import free_port


def test_a_port_already_listening_is_refused(tmp_path):
    container = Container(tmp_path)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        port = sock.getsockname()[1]
        runner = ServerRunner(container, port=port)
        assert runner.run() == PORT_IN_USE


def test_a_home_another_gateway_already_holds_is_refused(tmp_path):
    container = Container(tmp_path)
    HomeLock(container.home.gateway_lock_file).acquire(port=1)
    runner = ServerRunner(container, port=0)
    assert runner.run() == HOME_IN_USE


def test_context_settings_it_cannot_run_stop_it_before_serving(tmp_path):
    """``[context."<id>"]`` is checked once the home is held, before uvicorn starts; the home
    is let go again."""
    container = Container(tmp_path)
    container.home.config_file.write_text('[context."qwen9"]\nctx_size = 8192\n',
                                          encoding="utf-8")
    with pytest.raises(ConfigError, match="no pinned model has the id 'qwen9'"):
        ServerRunner(container, port=free_port()).run()
    HomeLock(container.home.gateway_lock_file).acquire(port=1)


class TestLogging:
    """``serve`` logs through one handler in the home's ``[logging] format``; uvicorn's own
    configuration and access log are off."""

    @pytest.fixture
    def served(self, monkeypatch):
        import uvicorn

        seen = {}

        class FakeServer:
            def __init__(self, config):
                seen["config"] = config

            def handle_exit(self, *_args):
                pass

            def run(self):
                seen["ran"] = True

        monkeypatch.setattr(uvicorn, "Server", FakeServer)
        monkeypatch.setattr(LogSetup, "configure",
                            staticmethod(lambda fmt: seen.setdefault("format", fmt)))
        monkeypatch.delenv(LOG_FORMAT_ENV, raising=False)
        return seen

    def test_uvicorn_runs_without_its_own_logging_config_or_access_log(self, tmp_path, served):
        assert ServerRunner(Container(tmp_path), port=free_port()).run() == 0
        assert served["ran"]
        assert served["config"].log_config is None and served["config"].access_log is False

    def test_the_handler_gets_the_homes_format(self, tmp_path, served):
        container = Container(tmp_path)
        container.home.config_file.write_text('[logging]\nformat = "json"\n', encoding="utf-8")
        ServerRunner(container, port=free_port()).run()
        assert served["format"] == "json"

    def test_a_format_it_does_not_know_stops_it_before_serving(self, tmp_path, served):
        container = Container(tmp_path)
        container.home.config_file.write_text('[logging]\nformat = "xml"\n', encoding="utf-8")
        with pytest.raises(ConfigError, match="log format"):
            ServerRunner(container, port=free_port()).run()
        assert "ran" not in served and "format" not in served
        HomeLock(container.home.gateway_lock_file).acquire(port=1)


def test_a_bad_log_format_is_the_config_failure_of_serve(tmp_path, monkeypatch, capsys):
    import json

    from omnia_infer.cli import main

    (tmp_path / "config.toml").write_text('[logging]\nformat = "xml"\n', encoding="utf-8")
    monkeypatch.setenv(LOG_FORMAT_ENV, "")
    assert main(["serve", "--home", str(tmp_path), "--port", str(free_port())]) == 1
    error = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert error["code"] == "config" and "log format" in error["message"]
