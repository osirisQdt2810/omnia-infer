"""``MultiProcessGateway``: the supervisor's order of things. Startup: the container's own steps,
then the channel opened, then the workers started. Shutdown: every worker told to drain the
moment it begins (the public socket and the route table's watches let go) and waited for while
the supervisor's own listeners still serve, then the channel closed, and only then the agents
and models; a second signal kills the workers."""

from __future__ import annotations

import signal

from omnia_infer.server.bootstrap.container import Container
from omnia_infer.server.bootstrap.gateway import MultiProcessGateway, SharedListener


class Fleet:
    def __init__(self, said: list) -> None:
        self.said = said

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
                                  listener=listener, fleet=Fleet(said))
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
