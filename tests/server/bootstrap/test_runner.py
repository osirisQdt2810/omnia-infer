"""``ServerRunner``'s own guards: a taken port, or a home another gateway already holds, are
refused before anything (uvicorn, a model) is started. The serving loop itself is not run
here — that is what ``test_container.py``'s ``TestClient`` already proves builds correctly."""

from __future__ import annotations

import socket

import pytest

from omnia_infer.core.errors import ConfigError
from omnia_infer.core.home import HomeLock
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
