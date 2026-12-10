"""``ServerRunner``: one home's ``Container`` -> a running gateway — the home lock, the port
check, the ``[context]`` check, the log format, SIGHUP, ``--exit-with-stdin``, uvicorn (§2.9).

    ServerRunner          serves until told to stop; returns the exit code
    ServerAlreadyRunning  another gateway holds this home, or its port is taken
    StdinWatch            stops the server gracefully, models first, once stdin reaches its end
    PORT_IN_USE, HOME_IN_USE  ``serve``'s exit codes for those two refusals

Every log line, uvicorn's own included, goes to stderr through the one handler
:class:`~omnia_infer.core.telemetry.LogSetup` installs, in ``[logging] format``; uvicorn's
access log is off, the gateway's own access line (``TelemetryMiddleware``) takes its place.

``--exit-with-stdin`` is how a parent that may die without a word (killed from a task manager)
ends the gateway: its end of the pipe closes with it, whatever killed it.

With ``--agents per-gpu`` the same server also listens on a second socket, a loopback port of
its own that only the agent processes dial (``ListenerSplit`` sends each connection to its app
by the port it came in on); without it, uvicorn runs exactly as before. With ``[nodes] listen``
other machines' agents dial a listener of their own (the container's ``SideListener``), whose
port is checked here with the public one.
"""

from __future__ import annotations

import os
import signal
import socket
import sys
import threading
from typing import TYPE_CHECKING, Optional

from omnia_infer.core.home import HomeInUse, HomeLock, LoggingStore
from omnia_infer.core.process.loopback_port import LoopbackPort
from omnia_infer.core.telemetry import LogSetup

if TYPE_CHECKING:
    import uvicorn

    from omnia_infer.server.bootstrap.container import Container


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
        import uvicorn

        from omnia_infer.server.api.app import ApiApp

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
            app = ApiApp(self.container).build()
            control = self._control_socket() if self.container.agents == "per-gpu" else None
            if control is not None:
                app = self._split(app, control)
            config = uvicorn.Config(app, host=self.host, port=self.port, log_level="info",
                                    log_config=None, access_log=False)
            server = uvicorn.Server(config)
            if self.exit_with_stdin:
                StdinWatch(server).start()
            # Closing the terminal sends SIGHUP, whose default is to die on the spot, without
            # the lifespan shutdown: the models, each in a session of its own, would go on
            # holding their devices. Taken as uvicorn takes SIGTERM, it is a graceful exit.
            previous = self._on_hangup(server.handle_exit)
            try:
                if control is None:
                    server.run()
                else:
                    server.run(sockets=[config.bind_socket(), control])
            finally:
                if previous is not None:
                    self._on_hangup(previous)
                if control is not None:
                    control.close()
        finally:
            self._lock.release()
        return 0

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

    @staticmethod
    def _control_socket() -> socket.socket:
        """The agents' listener: a port of its own on 127.0.0.1 only, never on ``--host``."""
        control = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        control.bind(("127.0.0.1", 0))
        return control

    def _split(self, app, control: socket.socket):
        """``app`` on the public socket, the agents' control app on ``control``."""
        from omnia_infer.server.api.agent_app import AgentApp, ListenerSplit

        port = control.getsockname()[1]
        self.container.agents_url = f"http://127.0.0.1:{port}"
        return ListenerSplit(app, AgentApp(self.container.agent_control).build(), port)

    @staticmethod
    def _on_hangup(handler) -> Optional[object]:
        """Take SIGHUP as ``handler`` takes it, where there is one; the previous handler, or
        None. Windows has no SIGHUP: closing a console window ends its programs another way."""
        if not hasattr(signal, "SIGHUP"):
            return None
        return signal.signal(signal.SIGHUP, handler)
