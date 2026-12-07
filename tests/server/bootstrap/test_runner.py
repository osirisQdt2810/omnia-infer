"""``ServerRunner``'s own guards: a taken port, or a home another gateway already holds, are
refused before anything (uvicorn, a model) is started. The serving loop itself is not run
here — that is what ``test_container.py``'s ``TestClient`` already proves builds correctly."""

from __future__ import annotations

import socket

from omnia_infer.core.home import HomeLock
from omnia_infer.server.bootstrap.container import Container
from omnia_infer.server.bootstrap.runner import HOME_IN_USE, PORT_IN_USE, ServerRunner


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
