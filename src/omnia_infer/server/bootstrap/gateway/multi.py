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

Which implementation the workers are (omnia-infer's own Python, or the native worker of
``[gateway] worker = "go"`` or ``OMNIA_INFER_GATEWAY_WORKER``, 1.1, D44) is decided once, as the
server is built: it depends only on ``GatewayWorker``, chosen by ``GatewayWorkerSelector``.

``POST /admin/gateway/recycle`` replaces the workers one at a time (1.0, D36). Where a worker's
exit rebinds the socket (Windows), the workers are started on whichever socket is current, and
a rebind that cannot bind the address again ends the server with exit 3 (``PORT_IN_USE``), after
a drain, so its service manager starts it again.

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
    from omnia_infer.server.bootstrap.gateway.implementations import GatewayWorker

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
                 fleet: Optional[GatewayWorkers] = None,
                 worker: Optional["GatewayWorker"] = None) -> None:
        """``listener``: the public socket (bound on ``host:port`` by :meth:`serve` when
        None); ``fleet``: the workers (this platform's processes when None); ``worker``: their
        implementation (:meth:`gateway_worker`'s when None)."""
        super().__init__(container, host=host, port=port, exit_with_stdin=exit_with_stdin)
        self.workers = workers
        self._listener = listener
        self._fleet = fleet
        self._worker = worker
        self._channel_address = ""
        self._server: Optional[uvicorn.Server] = None
        #: What :meth:`serve` returns: 0, or ``PORT_IN_USE`` once a rebind lost the address.
        self.exit_code = 0

    @property
    def fleet(self) -> GatewayWorkers:
        assert self._fleet is not None, "the fleet is built with the server"
        return self._fleet

    def serve(self) -> int:
        """Bind the public socket, then serve the admin and control apps until told to stop.

        Raises:
            OSError: the public address could not be bound.
        """
        self._listener = self._listener or SharedListener.bind(self.host, self.port)
        server, sockets = self.server()
        try:
            self._watched(server, lambda: server.run(sockets=sockets))
        finally:
            for sock in sockets:
                sock.close()
            self.listener.close()
        return self.exit_code

    @property
    def listener(self) -> SharedListener:
        """The public socket now (a rebind replaces the one first bound)."""
        if self._fleet is not None:
            return self._fleet.listener
        assert self._listener is not None, "the socket is bound with the server"
        return self._listener

    def server(self) -> tuple[uvicorn.Server, list[socket.socket]]:
        """The supervisor's uvicorn and its two loopback sockets (admin, control): what
        :meth:`serve` runs, and a test runs in its own loop."""
        from omnia_infer.core.home import LoggingStore
        from omnia_infer.server.api.agent_app import AgentApp, ListenerSplit
        from omnia_infer.server.api.app import ApiApp

        container, listener = self.container, self._listener
        assert listener is not None and container.gateway_channel is not None
        admin, control = self._loopback(), self._loopback()
        container.agents_url = f"http://127.0.0.1:{control.getsockname()[1]}"
        container.admin_url = f"http://127.0.0.1:{admin.getsockname()[1]}"
        container.listen_share = lambda pid: self.listener.share_for(pid)
        if self._fleet is None:
            home = container.home.root
            worker = self._worker = self._worker or self.gateway_worker()
            self._fleet = GatewayWorkers(
                self.workers, lambda spec: worker.command_line(
                    spec, channel=self._channel_address,
                    control=container.agents_url, admin=container.admin_url, home=home,
                    fd=self.listener.inherit_fd()),
                container.gateway_channel, listener, secret=container.run_secret,
                log_format=LoggingStore(container.home.config_file).format(),
                logs_dir=container.home.logs_dir, metrics=container.process_metrics)
        self._fleet.on_socket_lost = self._socket_lost
        container.control_service.recycler = self.recycle
        if container.process_metrics is not None:
            container.process_metrics.states = self._fleet.counts
        app = ApiApp(container).build()
        app.router.on_startup.append(self._start)
        app.router.on_shutdown.insert(0, container.gateway_channel.stop)
        split = ListenerSplit(app, AgentApp(container.agent_control).build(),
                              control.getsockname()[1])
        config = uvicorn.Config(split, log_level="info", log_config=None, access_log=False)
        self._server = _SupervisorServer(config, self)
        return self._server, [admin, control]

    def gateway_worker(self) -> "GatewayWorker":
        """The workers' implementation for this home (one place decides it:
        ``GatewayWorkerSelector``), prepared.

        Raises:
            ConfigError: ``[gateway]`` or ``OMNIA_INFER_GATEWAY_COMMAND`` is malformed.
        """
        from omnia_infer.core.home import GatewayStore
        from omnia_infer.server.bootstrap.gateway.implementations import GatewayWorkerSelector

        settings = GatewayStore(self.container.home.config_file).settings()
        return GatewayWorkerSelector(self.container.home, self.container.version).select(
            settings)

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

    def recycle(self) -> int:
        """Begin replacing the workers one at a time; how many there are.

        Raises:
            RuntimeError: ``busy``: shutting down, or a recycle still runs.
        """
        self.fleet.begin_recycle()
        return self.workers

    def _socket_lost(self, exc: BaseException) -> None:
        """A rebind could not bind the address again: drain and exit 3."""
        from omnia_infer.server.bootstrap.runner import PORT_IN_USE

        _LOG.error("the public socket %s:%d could not be bound again (%s): stopping, exit %d",
                   self.host, self.port, exc, PORT_IN_USE)
        self.exit_code = PORT_IN_USE
        if self._server is not None:
            self._server.should_exit = True

    def begin_drain(self) -> None:
        """The shutdown begins: every worker told to drain, the route table's watches answered,
        and this process's copy of the public socket closed (the workers close theirs)."""
        if self._fleet is not None:
            self._fleet.begin_drain()
        self.container.model_manager.routes.close()
        if self._fleet is not None or self._listener is not None:
            self.listener.close()

    async def drain(self) -> None:
        """Shutdown's first step: every worker told to drain, then waited for until it is gone
        (:meth:`GatewayWorkers.kill` ends the wait)."""
        self.begin_drain()
        if self._fleet is not None:
            await self._fleet.drain()
