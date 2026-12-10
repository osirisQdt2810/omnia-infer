"""Whether a listening port is free, asked the way a server binding it would ask."""

from __future__ import annotations

import asyncio
import os
import socket
import time


class LoopbackPort:
    """One ``host:port`` a server is about to listen on."""

    def __init__(self, port: int, host: str = "127.0.0.1") -> None:
        self.host = host
        self.port = port

    def is_free(self) -> bool:
        """Whether nothing listens here: ``host:port`` can be bound.

        Bound with SO_REUSEADDR, as the engines' own servers and uvicorn bind: a connection from
        the last run still in TIME_WAIT is not a listener. Not on Windows: there SO_REUSEADDR
        binds over a live listener, so every port would look free, and a plain bind already
        ignores TIME_WAIT. An IPv6 host (``::1``) is bound with an IPv6 socket.
        """
        family = socket.AF_INET6 if ":" in self.host else socket.AF_INET
        with socket.socket(family, socket.SOCK_STREAM) as sock:
            if os.name != "nt":
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((self.host, self.port))
            except OSError:
                return False
        return True

    async def released(self, within: float) -> None:
        """Wait, up to ``within`` seconds, for the port to come free.

        After a stop, the only listener there was the engine's own, and macOS frees a dead
        listener's port up to a millisecond after its process is gone: a start straight after
        would still find it taken, and blame a leftover.
        """
        deadline = time.monotonic() + within
        while not self.is_free() and time.monotonic() < deadline:
            await asyncio.sleep(0.01)

    @staticmethod
    def any_free(*, besides: tuple[int, ...] = ()) -> int:
        """A loopback port nothing listens on now, other than ``besides``."""
        while True:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            if port not in besides:
                return port
