"""``Gateway``: the data plane's shape, how requests reach the router and the waiting rooms
(D27): in this one process (``SingleProcessGateway``, ``[gateway] workers = 1``), or through a
supervisor and its gateway worker processes (``MultiProcessGateway``). ``ServerRunner`` chooses
one, in one place, once the home is held; whatever a shape keeps of a request's state (routes,
quotas, rooms, the KV index) it is given as an interface, never inherits.

Holds: ``StdinWatch`` (stops a server gracefully once stdin reaches its end) and ``Gateway``
(the ABC, with what both shapes do around their server: SIGHUP and ``--exit-with-stdin``).

``--exit-with-stdin`` is how a parent that may die without a word (killed from a task manager)
ends the gateway: its end of the pipe closes with it, whatever killed it.
"""

from __future__ import annotations

import abc
import os
import signal
import sys
import threading
from typing import TYPE_CHECKING, Any, Callable, Optional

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


class Gateway(abc.ABC):
    """The data plane's shape: how requests reach the router and the rooms (D27)."""

    def __init__(self, container: "Container", *, host: str, port: int,
                 exit_with_stdin: bool = False) -> None:
        self.container = container
        self.host = host
        self.port = port
        self.exit_with_stdin = exit_with_stdin

    @abc.abstractmethod
    def serve(self) -> int:
        """Serve until told to stop (``ServerRunner`` holds the home, and keeps the exit codes
        of its own refusals); 0."""

    def _watched(self, server: "uvicorn.Server", run: Callable[[], Any]) -> None:
        """``run()`` ``server``, stopped by stdin's end (``--exit-with-stdin``) and, like
        SIGTERM, by SIGHUP."""
        if self.exit_with_stdin:
            StdinWatch(server).start()
        # Closing the terminal sends SIGHUP, whose default is to die on the spot, without
        # the lifespan shutdown: the models, each in a session of its own, would go on
        # holding their devices. Taken as uvicorn takes SIGTERM, it is a graceful exit.
        previous = self._on_hangup(server.handle_exit)
        try:
            run()
        finally:
            if previous is not None:
                self._on_hangup(previous)

    @staticmethod
    def _on_hangup(handler) -> Optional[object]:
        """Take SIGHUP as ``handler`` takes it, where there is one; the previous handler, or
        None. Windows has no SIGHUP: closing a console window ends its programs another way."""
        if not hasattr(signal, "SIGHUP"):
            return None
        return signal.signal(signal.SIGHUP, handler)
