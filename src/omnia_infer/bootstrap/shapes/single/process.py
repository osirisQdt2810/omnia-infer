"""``SingleProcessGateway``: ``[gateway] workers = 1``, the desktop's shape and every server's
until 0.18: one process serves the API, routes and admits each request, and runs the
coordinator; uvicorn on the public socket, as 0.17 ran it.

With ``--agents per-gpu`` the same server also listens on a second socket, a loopback port of
its own that only the agent processes dial (``ListenerSplit`` sends each connection to its app
by the port it came in on); without it, uvicorn runs exactly as before.
"""

from __future__ import annotations

import socket
from typing import TYPE_CHECKING, Any, Optional

from omnia_infer.bootstrap.shapes.shape import Gateway

if TYPE_CHECKING:
    from starlette.types import ASGIApp


class SingleProcessGateway(Gateway):
    """Requests reach the coordinator's own pools in this process (D27): the route table is the
    publisher's live rows, quotas the ledger itself, rooms and the choice ``ModelManager``'s."""

    def serve(self) -> int:
        import uvicorn

        control = self._control_socket() if self.container.agents == "per-gpu" else None
        app = self.app(control)
        config = uvicorn.Config(app, host=self.host, port=self.port, log_level="info",
                                log_config=None, access_log=False)
        server = uvicorn.Server(config)
        try:
            self._watched(server, lambda: self._run(server, config, control))
        finally:
            if control is not None:
                control.close()
        return 0

    def app(self, control: Optional[socket.socket] = None) -> "ASGIApp":
        """The API, and with ``control`` the agents' control app on that socket too."""
        from omnia_infer.gateway.api.app import ApiApp

        app = ApiApp(self.container).build()
        return self._split(app, control) if control is not None else app

    @staticmethod
    def _run(server: Any, config: Any, control: Optional[socket.socket]) -> None:
        if control is None:
            server.run()
        else:
            server.run(sockets=[config.bind_socket(), control])

    @staticmethod
    def _control_socket() -> socket.socket:
        """The agents' listener: a port of its own on 127.0.0.1 only, never on ``--host``."""
        control = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        control.bind(("127.0.0.1", 0))
        return control

    def _split(self, app, control: socket.socket):
        """``app`` on the public socket, the agents' control app on ``control``."""
        from omnia_infer.coordinator.agents.listener.app import AgentApp, ListenerSplit

        port = control.getsockname()[1]
        self.container.agents_url = f"http://127.0.0.1:{port}"
        return ListenerSplit(app, AgentApp(self.container.agent_control).build(), port)
