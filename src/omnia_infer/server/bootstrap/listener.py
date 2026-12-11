"""``SideListener``: one more ASGI app served on a socket of its own, inside an event loop that
already runs (the gateway's, or a node agent's), with TLS when given a certificate: the nodes'
control listener of a gateway (``[nodes] listen``) and a node agent's data port.

It binds its socket itself, so a port in use is an ``OSError`` here, not uvicorn's exit, and it
drives uvicorn's ``Server.startup(sockets)``/``shutdown()`` directly: no lifespan (its apps keep
none) and no signal handlers (the process's own stay as they are). Those two calls are not
documented uvicorn API; ``tests/server/bootstrap/test_listener.py`` pins how they behave.
"""

from __future__ import annotations

import logging
import os
import socket
from typing import Any, ClassVar, Optional

_LOG = logging.getLogger(__name__)


class SideListener:
    """``app`` on ``host:port`` (port 0: any free one), over TLS with ``certfile``/``keyfile``."""

    #: How long a stop waits for requests (a long-poll, a stream) before it cancels them.
    grace_seconds: ClassVar[float] = 5.0

    def __init__(self, app: Any, *, host: str, port: int, certfile: str = "",
                 keyfile: str = "") -> None:
        self.app = app
        self.host = host
        self.port = port
        self.certfile = certfile
        self.keyfile = keyfile
        self._server: Optional[Any] = None
        self._socket: Optional[socket.socket] = None

    @property
    def tls(self) -> bool:
        return bool(self.certfile)

    async def start(self) -> int:
        """Listen; the port bound.

        Raises:
            OSError: the address could not be bound (its port is in use).
            ssl.SSLError, FileNotFoundError: the certificate or key could not be read.
        """
        import uvicorn

        config = uvicorn.Config(self.app, lifespan="off", log_config=None, access_log=False,
                                ssl_certfile=self.certfile or None,
                                ssl_keyfile=self.keyfile or None,
                                timeout_graceful_shutdown=int(self.grace_seconds))
        config.load()
        self._socket = self._bind()
        self._server = uvicorn.Server(config)
        # What Server.serve() sets before its startup(): lifespan "off" here, so a no-op.
        self._server.lifespan = config.lifespan_class(config)
        await self._server.startup(sockets=[self._socket])
        port = self._socket.getsockname()[1]
        _LOG.info("listening on %s:%d (%s)", self.host, port, "TLS" if self.tls else "plain")
        return port

    def _bind(self) -> socket.socket:
        family = socket.AF_INET6 if ":" in self.host else socket.AF_INET
        sock = socket.socket(family, socket.SOCK_STREAM)
        try:
            if os.name != "nt":  # Windows' SO_REUSEADDR lets another process take the port
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((self.host, self.port))
        except OSError:
            sock.close()
            raise
        return sock

    async def stop(self) -> None:
        """Stop accepting, let what runs finish within :attr:`grace_seconds`, and close."""
        server, self._server = self._server, None
        if server is not None:
            await server.shutdown(sockets=[self._socket] if self._socket else None)
        self._socket = None
