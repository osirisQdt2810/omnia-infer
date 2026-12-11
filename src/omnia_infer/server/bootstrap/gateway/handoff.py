"""``SharedListener``: the public socket of a multi-process gateway (D28), bound once by the
supervisor and accepted on by every gateway worker, on every operating system: a POSIX worker
inherits its descriptor (``pass_fds``; no other descriptor of the supervisor's reaches it,
PEP 446), a Windows worker is given it shared for its pid (``socket.share``, in ``Welcome``).

One bind means a port in use is refused as one process refuses it, and the backlog belongs to
the socket: a worker that dies loses only the connections it had accepted. The supervisor
listens at once, so a connection made before any worker accepts waits in the backlog.

Holds: ``SharedListener``.
"""

from __future__ import annotations

import base64
import os
import socket
from typing import ClassVar, Optional


class SharedListener:
    """One listening socket, to be served by other processes."""

    #: The backlog the socket listens with (uvicorn's own default).
    backlog: ClassVar[int] = 2048

    def __init__(self, sock: socket.socket) -> None:
        self._socket = sock

    @classmethod
    def bind(cls, host: str, port: int) -> SharedListener:
        """Bind ``host:port`` and listen, as uvicorn binds its own socket.

        Raises:
            OSError: the address could not be bound (its port is in use).
        """
        family = socket.AF_INET6 if ":" in host else socket.AF_INET
        sock = socket.socket(family, socket.SOCK_STREAM, socket.IPPROTO_TCP)
        try:
            if os.name != "nt":  # Windows' SO_REUSEADDR lets another process take the port
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((host, port))
            sock.listen(cls.backlog)
        except OSError:
            sock.close()
            raise
        return cls(sock)

    @property
    def socket(self) -> socket.socket:
        return self._socket

    @property
    def port(self) -> int:
        return self._socket.getsockname()[1]

    def inherit_fd(self) -> Optional[int]:
        """POSIX: the descriptor a worker is started with (``pass_fds``); None on Windows."""
        return None if os.name == "nt" else self._socket.fileno()

    def share_for(self, pid: int) -> str:
        """Windows: the socket shared with process ``pid``, base64; "" elsewhere."""
        if os.name != "nt":
            return ""
        return base64.b64encode(self._socket.share(pid)).decode()  # type: ignore[attr-defined]

    @staticmethod
    def adopt(fd: Optional[int], share: str) -> socket.socket:
        """A worker's copy: from what Windows shared with it, else its inherited descriptor.

        Raises:
            ValueError: it was given neither.
            OSError: neither is a socket it can use.
        """
        if share:
            return socket.fromshare(base64.b64decode(share))  # type: ignore[attr-defined]
        if fd is None:
            raise ValueError("a gateway worker needs --listen-fd (POSIX) or a shared socket")
        return socket.socket(fileno=fd)

    def close(self) -> None:
        self._socket.close()
