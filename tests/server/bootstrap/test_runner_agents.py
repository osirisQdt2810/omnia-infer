"""``ServerRunner`` with ``--agents per-gpu``: a second socket, bound on 127.0.0.1 only, carries
the agents' control app (``ListenerSplit``) and uvicorn serves both sockets; without it, uvicorn
runs exactly as before."""

from __future__ import annotations

import pytest

from omnia_infer.core.home import LOG_FORMAT_ENV
from omnia_infer.core.telemetry import LogSetup
from omnia_infer.server.api.agent_app import ListenerSplit
from omnia_infer.server.bootstrap.container import Container
from omnia_infer.server.bootstrap.gateway.single.process import SingleProcessGateway
from omnia_infer.server.bootstrap.runner import ServerRunner
from tests.helpers import free_port


@pytest.fixture
def served(monkeypatch):
    import uvicorn

    seen = {}

    class FakeServer:
        def __init__(self, config):
            seen["config"] = config

        def handle_exit(self, *_args):
            pass

        def run(self, sockets=None):
            seen["sockets"] = [s.getsockname() for s in sockets] if sockets else None

    monkeypatch.setattr(uvicorn, "Server", FakeServer)
    monkeypatch.setattr(LogSetup, "configure", staticmethod(lambda fmt: None))
    monkeypatch.delenv(LOG_FORMAT_ENV, raising=False)
    return seen


def test_the_control_socket_is_on_loopback_only():
    control = SingleProcessGateway._control_socket()
    try:
        assert control.getsockname()[0] == "127.0.0.1" and control.getsockname()[1] > 0
    finally:
        control.close()


def test_per_gpu_serves_the_public_and_the_control_socket(tmp_path, served):
    container = Container(tmp_path, agents="per-gpu")
    port = free_port()
    assert ServerRunner(container, port=port).run() == 0
    public, control = served["sockets"]
    assert public == ("127.0.0.1", port) and control[0] == "127.0.0.1"
    assert container.agents_url == f"http://127.0.0.1:{control[1]}"
    app = served["config"].app
    assert isinstance(app, ListenerSplit) and app.agents_port == control[1]


def test_local_runs_uvicorn_as_before(tmp_path, served):
    assert ServerRunner(Container(tmp_path), port=free_port()).run() == 0
    assert served["sockets"] is None
    assert not isinstance(served["config"].app, ListenerSplit)
