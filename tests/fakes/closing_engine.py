"""``ClosingEngine``: an engine on a real socket that promises to keep its connection and ends it
after a streamed reply, as llama-server does: a request sent on it meanwhile is lost. It says
which requests it read, which were lost that way, and over how many connections they came.

Asked to (``drops``), it reads each request whole and ends the connection without an answer."""

from __future__ import annotations

import asyncio
import contextlib
import json
from typing import Any, Optional

_EVENT = b'data: {"choices": [{"delta": {"content": "x"}}]}\n\n'


class ClosingEngine:
    #: Between a streamed reply's last byte and the connection's end: a request sent on it at once
    #: always comes in time to be lost.
    lingers = 0.05

    def __init__(self, *, drops: bool = False) -> None:
        self.drops = drops
        #: The ``n`` of each request it read, in order.
        self.read: list[int] = []
        self.lost = self.connections = self.port = 0
        self._server: Optional[asyncio.Server] = None

    async def __aenter__(self) -> "ClosingEngine":
        self._server = await asyncio.start_server(self._connected, "127.0.0.1", 0)
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *_exc: Any) -> None:
        assert self._server is not None
        self._server.close()

    @staticmethod
    def request(n: int, *, stream: bool) -> bytes:
        return json.dumps({"n": n, "stream": stream}).encode()

    async def _connected(self, reader: asyncio.StreamReader,
                         writer: asyncio.StreamWriter) -> None:
        self.connections += 1
        with contextlib.suppress(asyncio.IncompleteReadError, ConnectionError):
            while await self._answered(reader, writer):
                pass
        writer.close()

    async def _answered(self, reader: asyncio.StreamReader,
                        writer: asyncio.StreamWriter) -> bool:
        """One request read and answered; whether another may follow on this connection."""
        head = (await reader.readuntil(b"\r\n\r\n")).decode("latin-1").lower().split("\r\n")
        said = dict(line.split(": ", 1) for line in head[1:] if line)
        asked = json.loads(await reader.readexactly(int(said["content-length"])))
        self.read.append(asked["n"])
        if self.drops:
            return False
        only_one = said.get("connection") == "close"
        kept = b"Connection: close" if only_one else b"Keep-Alive: timeout=5, max=100"
        if not asked["stream"]:
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n" + kept
                         + b"\r\nContent-Length: 2\r\n\r\n{}")
            await writer.drain()
            return not only_one
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n" + kept
                     + b"\r\nTransfer-Encoding: chunked\r\n\r\n"
                     + b"%x\r\n%s\r\n0\r\n\r\n" % (len(_EVENT), _EVENT))
        await writer.drain()
        if not only_one:
            with contextlib.suppress(asyncio.TimeoutError):
                self.lost += bool(await asyncio.wait_for(reader.read(1), self.lingers))
        return False
