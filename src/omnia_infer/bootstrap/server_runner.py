"""``ServerRunner``: one home's :class:`~omnia_infer.bootstrap.container.Container` -> a running
gateway — the home lock, the port check, SIGHUP, ``--exit-with-stdin``, uvicorn (§2.9).

``home/migration/`` (an existing 0.3/0.4/0.5 *managed* home onto the 0.6 layout) is not part of
this PR (see ``home/__init__.py``); ``ServerRunner`` serves a 0.6 home as ``omnia-infer init``
leaves it today.
"""

from __future__ import annotations

import signal
from typing import TYPE_CHECKING, Optional

from omnia_infer.bootstrap.stdin_watch import StdinWatch
from omnia_infer.home import HomeInUse, HomeLock
from omnia_infer.serving.process.loopback_port import LoopbackPort

if TYPE_CHECKING:
    from omnia_infer.bootstrap.container import Container

#: ``serve``'s exit code when something already listens on its port, or the home is in use.
PORT_IN_USE = 3
HOME_IN_USE = 4


class ServerAlreadyRunning(RuntimeError):
    """Another gateway already holds this home, or its port is already taken."""


class ServerRunner:
    def __init__(self, container: "Container", *, host: str = "127.0.0.1", port: int = 11535,
                exit_with_stdin: bool = False) -> None:
        self.container = container
        self.host = host
        self.port = port
        self.exit_with_stdin = exit_with_stdin
        self._lock = HomeLock(container.home.gateway_lock_file)

    def run(self) -> int:
        """Serve until told to stop; the exit code (0 done, or one of the codes above)."""
        import uvicorn

        from omnia_infer.api.app_factory import ApiApp

        if not LoopbackPort(self.port, self.host).is_free():
            return PORT_IN_USE
        try:
            self._lock.acquire(self.port)
        except HomeInUse:
            return HOME_IN_USE
        try:
            app = ApiApp(self.container).build()
            server = uvicorn.Server(uvicorn.Config(app, host=self.host, port=self.port,
                                                   log_level="info"))
            if self.exit_with_stdin:
                StdinWatch(server).start()
            # Closing the terminal sends SIGHUP, whose default is to die on the spot, without
            # the lifespan shutdown: the models, each in a session of its own, would go on
            # holding their devices. Taken as uvicorn takes SIGTERM, it is a graceful exit.
            previous = self._on_hangup(server.handle_exit)
            try:
                server.run()
            finally:
                if previous is not None:
                    self._on_hangup(previous)
        finally:
            self._lock.release()
        return 0

    @staticmethod
    def _on_hangup(handler) -> Optional[object]:
        """Take SIGHUP as ``handler`` takes it, where there is one; the previous handler, or
        None. Windows has no SIGHUP: closing a console window ends its programs another way."""
        if not hasattr(signal, "SIGHUP"):
            return None
        return signal.signal(signal.SIGHUP, handler)
