"""A one-connection WebSocket server on loopback for the client's tests: the server side of
RFC 6455 (it reads masked frames, writes unmasked ones), scripted by a function of its own."""

from __future__ import annotations

import base64
import hashlib
import socket
import struct
import threading
from typing import Callable, Optional

GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


class ServerSide:
    """The accepted connection, after the handshake: frames both ways."""

    def __init__(self, conn: socket.socket, request: str) -> None:
        self.conn = conn
        self.request = request
        self._buffer = b""

    def _exactly(self, size: int) -> bytes:
        while len(self._buffer) < size:
            chunk = self.conn.recv(65536)
            if not chunk:
                raise EOFError
            self._buffer += chunk
        data, self._buffer = self._buffer[:size], self._buffer[size:]
        return data

    def read(self) -> tuple[int, bytes]:
        """``(opcode, payload)`` of the next frame (the client's are masked)."""
        head = self._exactly(2)
        opcode, length = head[0] & 0x0F, head[1] & 0x7F
        if length == 126:
            length = struct.unpack("!H", self._exactly(2))[0]
        elif length == 127:
            length = struct.unpack("!Q", self._exactly(8))[0]
        mask = self._exactly(4) if head[1] & 0x80 else b""
        payload = self._exactly(length)
        if mask:
            payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        return opcode, payload

    def send(self, opcode: int, payload: bytes, fin: bool = True) -> None:
        length = len(payload)
        first = (0x80 if fin else 0) | opcode
        if length < 126:
            head = struct.pack("!BB", first, length)
        elif length < 1 << 16:
            head = struct.pack("!BBH", first, 126, length)
        else:
            head = struct.pack("!BBQ", first, 127, length)
        self.conn.sendall(head + payload)

    def text(self, value: str) -> None:
        self.send(0x1, value.encode("utf-8"))

    def close(self, code: int = 1000) -> None:
        self.send(0x8, struct.pack("!H", code))


class SocketServer:
    """Serves one connection: answers the handshake with ``status`` (101 by default, else that
    status and ``body``), then runs ``script(side)`` on a thread of its own."""

    def __init__(self, script: Callable[[ServerSide], None], *, status: int = 101,
                 body: bytes = b"", bad_accept: bool = False) -> None:
        self.script = script
        self.status = status
        self.body = body
        self.bad_accept = bad_accept
        self.listener = socket.create_server(("127.0.0.1", 0))
        self.port = self.listener.getsockname()[1]
        self.side: Optional[ServerSide] = None
        self.errors: list[BaseException] = []
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def _serve(self) -> None:
        conn, _ = self.listener.accept()
        try:
            data = b""
            while b"\r\n\r\n" not in data:
                data += conn.recv(4096)
            request = data.decode("latin-1")
            key = next(line.split(":", 1)[1].strip() for line in request.split("\r\n")
                       if line.lower().startswith("sec-websocket-key:"))
            if self.status != 101:
                conn.sendall(f"HTTP/1.1 {self.status} No\r\nContent-Type: application/json\r\n"
                             f"Content-Length: {len(self.body)}\r\n\r\n".encode() + self.body)
                return
            accept = base64.b64encode(hashlib.sha1((key + GUID).encode()).digest()).decode()
            if self.bad_accept:
                accept = "nope"
            conn.sendall(("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
                          f"Connection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n")
                         .encode())
            self.side = ServerSide(conn, request)
            self.script(self.side)
        except BaseException as exc:  # noqa: BLE001 - reported to the test
            self.errors.append(exc)
        finally:
            conn.close()
            self.listener.close()

    def join(self) -> None:
        self.thread.join(timeout=10)
