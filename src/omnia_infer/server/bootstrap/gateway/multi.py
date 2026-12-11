"""``MultiProcessGateway``: ``[gateway] workers`` above 1 (0.18, D27-D30). This process is the
supervisor: the coordinator, as one process is, plus the gateway channel and the worker fleet;
N ``omnia-infer gateway`` processes serve the public socket it binds once (D28) and ask it to
admit each request (D29).

Its own uvicorn serves the admin app (``ApiApp``: everything a worker relays) on a private
loopback port, and the control app (the route table's ``Watch``, the quota ``Lease``, the
agents' calls) on another, split by port (``ListenerSplit``). Its startup, after the
container's, opens the channel and starts the workers. Shutting down (SIGTERM, SIGHUP,
``--exit-with-stdin``) first tells every worker to drain and closes its own copy of the public
socket, then waits with no bound for every worker to finish and exit (its own listeners still
serving them), and only then closes the channel and stops the agents and models (the container's
shutdown); a second signal kills the workers.

Holds: ``MultiProcessGateway``.
"""

from __future__ import annotations

import logging
import socket
from typing import TYPE_CHECKING, Any, Optional

import uvicorn

from omnia_infer.server.bootstrap.gateway.base import Gateway
from omnia_infer.server.bootstrap.gateway.fleet import GatewayWorkers
from omnia_infer.server.bootstrap.gateway.handoff import SharedListener

if TYPE_CHECKING:
    from omnia_infer.server.bootstrap.container import Container

_LOG = logging.getLogger(__name__)


class _SupervisorServer(uvicorn.Server):
    """uvicorn, with the workers drained first when the shutdown begins, while its own admin
    and control listeners still serve them (a relayed request, a quota report), and a second
    signal killing them."""

    def __init__(self, config: uvicorn.Config, gateway: "MultiProcessGateway") -> None:
        super().__init__(config)
        self._gateway = gateway

    def handle_exit(self, sig: int, frame: Any) -> None:
        if self.should_exit:
            _LOG.warning("a second signal: the gateway workers are killed")
            self._gateway.fleet.kill()
        super().handle_exit(sig, frame)

    async def shutdown(self, sockets: Optional[list[socket.socket]] = None) -> None:
        await self._gateway.drain()
        await super().shutdown(sockets=sockets)


class MultiProcessGateway(Gateway):
    """Requests reach the coordinator through gateway workers (D27): each reads the route table
    by ``Watch``, leases quotas, and is admitted here, centrally (D29)."""

    def __init__(self, container: "Container", *, host: str, port: int, workers: int,
                 exit_with_stdin: bool = False, listener: Optional[SharedListener] = None,
                 fleet: Optional[GatewayWorkers] = None) -> None:
        """``listener``: the public socket (bound on ``host:port`` by :meth:`serve` when
        None); ``fleet``: the workers (this platform's processes when None)."""
        super().__init__(container, host=host, port=port, exit_with_stdin=exit_with_stdin)
        self.workers = workers
        self._listener = listener
        self._fleet = fleet
        self._channel_address = ""

    @property
    def fleet(self) -> GatewayWorkers:
        assert self._fleet is not None, "the fleet is built with the server"
        return self._fleet

    def serve(self) -> int:
        """Bind the public socket, then serve the admin and control apps until told to stop.

        Raises:
            OSError: the public address could not be bound.
        """
        listener = self._listener = self._listener or SharedListener.bind(self.host,
                                                                           self.port)
        server, sockets = self.server()
        try:
            self._watched(server, lambda: server.run(sockets=sockets))
        finally:
            for sock in sockets:
                sock.close()
            listener.close()
        return 0

    def server(self) -> tuple[uvicorn.Server, list[socket.socket]]:
        """The supervisor's uvicorn and its two loopback sockets (admin, control): what
        :meth:`serve` runs, and a test runs in its own loop."""
        from omnia_infer.core.home import LoggingStore
        from omnia_infer.server.api.agent_app import AgentApp, ListenerSplit
        from omnia_infer.server.api.app import ApiApp
        from omnia_infer.server.bootstrap.commands.node.gateway import GatewayCommand

        container, listener = self.container, self._listener
        assert listener is not None and container.gateway_channel is not None
        admin, control = self._loopback(), self._loopback()
        container.agents_url = f"http://127.0.0.1:{control.getsockname()[1]}"
        container.admin_url = f"http://127.0.0.1:{admin.getsockname()[1]}"
        container.listen_share = listener.share_for
        if self._fleet is None:
            home, fd = container.home.root, listener.inherit_fd()
            self._fleet = GatewayWorkers(
                self.workers, lambda spec: GatewayCommand.command_line(
                    spec, channel=self._channel_address, control=container.agents_url,
                    admin=container.admin_url, home=home, fd=fd),
                container.gateway_channel, listener, secret=container.run_secret,
                log_format=LoggingStore(container.home.config_file).format(),
                logs_dir=container.home.logs_dir, metrics=container.process_metrics)
        if container.process_metrics is not None:
            container.process_metrics.states = self._fleet.counts
        app = ApiApp(container).build()
        app.router.on_startup.append(self._start)
        app.router.on_shutdown.insert(0, container.gateway_channel.stop)
        split = ListenerSplit(app, AgentApp(container.agent_control).build(),
                              control.getsockname()[1])
        config = uvicorn.Config(split, log_level="info", log_config=None, access_log=False)
        return _SupervisorServer(config, self), [admin, control]

    @staticmethod
    def _loopback() -> socket.socket:
        """A socket of its own on 127.0.0.1 (a free port), never on ``--host``."""
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        return sock

    async def _start(self) -> None:
        """Startup's last step: the channel opened, then the workers started."""
        port = await self.container.gateway_channel.start()
        self._channel_address = f"127.0.0.1:{port}"
        await self.fleet.start()
        _LOG.info("gateway workers: %d, on %s:%d", self.workers, self.host,
                  self._listener.port if self._listener is not None else self.port)

    def begin_drain(self) -> None:
        """The shutdown begins: every worker told to drain, the route table's watches answered,
        and this process's copy of the public socket closed (the workers close theirs)."""
        if self._fleet is not None:
            self._fleet.begin_drain()
        self.container.model_manager.routes.close()
        if self._listener is not None:
            self._listener.close()

    async def drain(self) -> None:
        """Shutdown's first step: every worker told to drain, then waited for until it is gone
        (:meth:`GatewayWorkers.kill` ends the wait)."""
        self.begin_drain()
        if self._fleet is not None:
            await self._fleet.drain()
