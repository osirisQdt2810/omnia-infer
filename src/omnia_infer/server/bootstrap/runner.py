"""``ServerRunner``: one home's ``Container`` -> a running gateway — the home lock, the port
check, the ``[context]`` check, the log format, then the gateway's shape (§2.9, D27):
``SingleProcessGateway`` for ``[gateway] workers = 1``, ``MultiProcessGateway`` for more.

    ServerRunner          serves until told to stop; returns the exit code
    ServerAlreadyRunning  another gateway holds this home, or its port is taken
    StdinWatch            stops the server gracefully, models first, once stdin reaches its end
    PORT_IN_USE, HOME_IN_USE  ``serve``'s exit codes for those two refusals

Every log line, uvicorn's own included, goes to stderr through the one handler
:class:`~omnia_infer.core.telemetry.LogSetup` installs, in ``[logging] format``; uvicorn's
access log is off, the gateway's own access line (``TelemetryMiddleware``) takes its place.
With ``[nodes] listen`` other machines' agents dial a listener of their own (the container's
``SideListener``), whose port is checked here with the public one.
"""

from __future__ import annotations

import os
import sys
import threading
from typing import TYPE_CHECKING

from omnia_infer.core.home import HomeInUse, HomeLock, LoggingStore
from omnia_infer.core.process.loopback_port import LoopbackPort
from omnia_infer.core.telemetry import LogSetup

if TYPE_CHECKING:
    import uvicorn

    from omnia_infer.server.bootstrap.container import Container
    from omnia_infer.server.bootstrap.gateway.shape import Gateway


class StdinWatch:
    def __init__(self, server: "uvicorn.Server") -> None:
        self._server = server

    def start(self) -> None:
        threading.Thread(target=self._watch, name="exit-with-stdin", daemon=True).start()

    def _watch(self) -> None:
        try:
            fd = sys.stdin.fileno() if sys.stdin is not None else -1
            while fd >= 0 and os.read(fd, 4096):
                pass
        except (OSError, ValueError):
            pass
        self._server.should_exit = True


#: ``serve``'s exit code when something already listens on its port, or the home is in use.
PORT_IN_USE = 3
HOME_IN_USE = 4


class ServerAlreadyRunning(RuntimeError):
    """Another gateway already holds this home, or its port is already taken."""


class ServerRunner:
    def __init__(self, container: "Container", *, host: str = "127.0.0.1", port: int = 8721,
                exit_with_stdin: bool = False) -> None:
        self.container = container
        self.host = host
        self.port = port
        self.exit_with_stdin = exit_with_stdin
        #: The address found in use, when :meth:`run` returns ``PORT_IN_USE``.
        self.busy = f"{host}:{port}"
        self._lock = HomeLock(container.home.gateway_lock_file)

    def run(self) -> int:
        """Serve until told to stop; the exit code (0 done, or one of the codes above)."""
        if not LoopbackPort(self.port, self.host).is_free():
            return PORT_IN_USE
        nodes = self.container.node_settings
        if nodes is not None and not LoopbackPort(nodes.port, nodes.host).is_free():
            self.busy = f"{nodes.host}:{nodes.port}"
            return PORT_IN_USE
        if nodes is not None and nodes.tls_cert:
            self._check_tls(nodes.tls_cert, nodes.tls_key)
        try:
            self._lock.acquire(self.port)
        except HomeInUse:
            return HOME_IN_USE
        try:
            log_format = LoggingStore(self.container.home.config_file).format()
            self.container.refresh_environment()
            self.container.check_context()
            LogSetup.configure(log_format)
            return self._gateway().serve()
        finally:
            self._lock.release()

    def _gateway(self) -> "Gateway":
        """The data plane's shape: the one place it is chosen (D27). One process for
        ``[gateway] workers = 1``; else a supervisor and its workers."""
        if self.container.gateway_workers <= 1:
            from omnia_infer.server.bootstrap.gateway.single import SingleProcessGateway

            return SingleProcessGateway(self.container, host=self.host, port=self.port,
                                        exit_with_stdin=self.exit_with_stdin)
        from omnia_infer.server.bootstrap.gateway.multi import MultiProcessGateway

        return MultiProcessGateway(self.container, host=self.host, port=self.port,
                                   workers=self.container.gateway_workers,
                                   exit_with_stdin=self.exit_with_stdin)

    @staticmethod
    def _check_tls(cert: str, key: str) -> None:
        """Load ``[nodes]``' certificate and key now: a failure at the listener's start, inside
        the server's startup, would end ``serve`` with code 0 having served nothing.

        Raises:
            ConfigError: they cannot be read, or do not go together.
        """
        import ssl

        from omnia_infer.core.errors import ConfigError

        try:
            ssl.create_default_context(ssl.Purpose.CLIENT_AUTH).load_cert_chain(cert, key)
        except (OSError, ssl.SSLError) as exc:
            raise ConfigError(f"[nodes] tls_cert/tls_key cannot be used: {exc}") from None
