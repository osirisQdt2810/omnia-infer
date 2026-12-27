"""``MultiProcessGateway``: the supervisor's order of things. Startup: the container's own steps,
then the channel opened, then the workers started. Shutdown: every worker told to drain the
moment it begins (the public socket and the route table's watches let go) and waited for while
the supervisor's own listeners still serve, then the channel closed, and only then the agents
and models; a second signal kills the workers. The workers are always handed the current socket
(a rebind replaces it), a lost socket ends the server with exit 3, and the admin recycle reaches
the fleet."""

from __future__ import annotations

import signal

from omnia_infer.server.bootstrap.container import Container
from omnia_infer.server.bootstrap.gateway.handoff import SharedListener
from omnia_infer.server.bootstrap.gateway.multi.supervisor import MultiProcessGateway


class Fleet:
    def __init__(self, said: list, listener=None) -> None:
        self.said = said
        self.listener = listener
        self.recycles = 0

    def begin_recycle(self):
        self.recycles += 1

    async def start(self):
        self.said.append("workers started")

    def begin_drain(self):
        self.said.append("drain told")

    async def drain(self):
        self.said.append("workers drained")

    def kill(self):
        self.said.append("workers killed")

    def counts(self):
        return {}


async def test_startup_and_shutdown_happen_in_order(tmp_path, monkeypatch):
    said: list[str] = []
    container = Container(tmp_path, workers=2)
    listener = SharedListener.bind("127.0.0.1", 0)
    gateway = MultiProcessGateway(container, host="127.0.0.1", port=listener.port, workers=2,
                                  listener=listener, fleet=Fleet(said, listener))
    channel = container.gateway_channel
    real_start, real_stop = channel.start, channel.stop

    async def start():
        said.append("channel opened")
        return await real_start()

    async def stop():
        said.append("channel closed")
        await real_stop()

    async def models():
        said.append("models stopped")

    monkeypatch.setattr(channel, "start", start)
    monkeypatch.setattr(channel, "stop", stop)
    monkeypatch.setattr(container, "model_manager_shutdown", models)
    server, sockets = gateway.server()
    assert container.agents_url.startswith("http://127.0.0.1:")
    assert container.admin_url.startswith("http://127.0.0.1:")
    assert container.agents_url != container.admin_url
    config = server.config
    config.load()
    server.lifespan = config.lifespan_class(config)
    await server.startup(sockets=sockets)
    assert said == ["channel opened", "workers started"]
    server.handle_exit(signal.SIGTERM, None)
    server.handle_exit(signal.SIGTERM, None)  # a second signal
    await server.shutdown(sockets=sockets)
    assert said == ["channel opened", "workers started", "workers killed", "drain told",
                    "workers drained", "channel closed", "models stopped"]
    assert container.model_manager.routes._closed
    assert listener.socket.fileno() == -1  # its copy of the public socket let go


def test_the_workers_are_handed_the_current_socket_and_a_lost_one_exits_3(tmp_path):
    from omnia_infer.server.bootstrap.runner import PORT_IN_USE

    container = Container(tmp_path, workers=2)
    first = SharedListener.bind("127.0.0.1", 0)
    fleet = Fleet([], first)
    gateway = MultiProcessGateway(container, host="127.0.0.1", port=first.port, workers=2,
                                  listener=first, fleet=fleet)
    server, sockets = gateway.server()
    try:
        shared: list[int] = []

        class Renewed:
            def share_for(self, pid):
                shared.append(pid)
                return "renewed"

        fleet.listener = Renewed()  # a rebind swapped the socket
        assert container.listen_share(4242) == "renewed" and shared == [4242]
        assert container.control_service.recycle() == 2 and fleet.recycles == 1
        fleet.on_socket_lost(OSError("the port is taken"))
        assert gateway.exit_code == PORT_IN_USE and server.should_exit
    finally:
        for sock in sockets:
            sock.close()
        first.close()


def test_one_process_has_no_workers_to_recycle(tmp_path):
    import pytest

    from omnia_infer.core.errors import NotConfigured

    with pytest.raises(NotConfigured):
        Container(tmp_path).control_service.recycle()
