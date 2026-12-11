"""``Gateway``: the data plane's shape, how requests reach the router and the waiting rooms
(D27): in this one process (``SingleProcessGateway``, ``[gateway] workers = 1``), or through a
supervisor and its gateway worker processes (``MultiProcessGateway``). ``ServerRunner`` chooses
one, in one place, once the home is held; whatever a shape keeps of a request's state (routes,
quotas, rooms, the KV index) it is given as an interface, never inherits.

``Gateway`` also holds what both shapes do around their server: SIGHUP taken as SIGTERM, and
``--exit-with-stdin`` (the runner's ``StdinWatch``: a parent that may die without a word ends
the gateway, its end of the pipe closing with it, whatever killed it).
"""

from __future__ import annotations

import abc
import signal
from typing import TYPE_CHECKING, Any, Callable, Optional

if TYPE_CHECKING:
    import uvicorn

    from omnia_infer.server.bootstrap.container import Container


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
            from omnia_infer.server.bootstrap.runner import StdinWatch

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
