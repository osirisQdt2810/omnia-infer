"""``[gateway] workers = 1`` is ``SingleProcessGateway``: 0.17's serve, moved; the runner chooses
the shape in one place, and keeps its own refusals' exit codes."""

from __future__ import annotations

from omnia_infer.server.api.agent_app import ListenerSplit
from omnia_infer.server.bootstrap.container import Container
from omnia_infer.server.bootstrap.gateway.multi.supervisor import MultiProcessGateway
from omnia_infer.server.bootstrap.gateway.single.process import SingleProcessGateway
from omnia_infer.server.bootstrap.runner import ServerRunner


def test_one_worker_is_one_process_and_more_a_supervisor(tmp_path):
    one = ServerRunner(Container(tmp_path / "one"), port=0)._gateway()
    assert type(one) is SingleProcessGateway
    many = ServerRunner(Container(tmp_path / "many", workers=3), port=0)._gateway()
    assert type(many) is MultiProcessGateway and many.workers == 3


def test_its_app_is_the_api_and_with_agents_the_control_app_beside_it(tmp_path):
    container = Container(tmp_path, agents="per-gpu")
    gateway = SingleProcessGateway(container, host="127.0.0.1", port=0)
    assert not isinstance(gateway.app(), ListenerSplit)
    control = gateway._control_socket()
    try:
        app = gateway.app(control)
        assert isinstance(app, ListenerSplit) and app.agents_port == control.getsockname()[1]
        assert container.agents_url.endswith(f":{control.getsockname()[1]}")
    finally:
        control.close()
