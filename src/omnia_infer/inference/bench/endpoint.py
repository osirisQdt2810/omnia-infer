"""Where a benchmark's requests go: an OpenAI-compatible chat endpoint, read line by line.

Holds: ``ChatReply`` (a reply's status, headers and lines as they arrive), ``ChatEndpoint`` (the
one call a run makes, so a test can stand in for the network), ``HttpProtocolError`` and
``HttpChatEndpoint`` (HTTP/1.1 over asyncio streams).

One event loop, no threads (architecture §6.13): each client of a run is a task, and each holds
a kept-alive connection of its own while it reads a reply. A line is handed over the moment it
arrives, chunked framing removed, so each token's time is its own.
"""

from __future__ import annotations

import asyncio
import dataclasses
import ssl
from typing import AsyncIterator, Callable, ClassVar, Mapping, Optional, Protocol
from urllib.parse import urlsplit

import omnia_infer
from omnia_infer.client.schemas.values import MODE_HEADER

#: The most a status line or a header line may hold.
_LINE_LIMIT = 64 * 1024


@dataclasses.dataclass
class ChatReply:
    status: int
    #: Header names in lower case.
    headers: Mapping[str, str]
    lines: AsyncIterator[bytes]
    #: Called once the reply is read, or given up on.
    close: Callable[[], None]


class ChatEndpoint(Protocol):
    async def open(self, body: bytes, headers: Mapping[str, str]) -> ChatReply:
        """Send one chat request; its reply, before its body is read.

        Raises:
            OSError: it could not be sent (refused, reset, timed out, not HTTP).
        """
        ...


class HttpProtocolError(OSError):
    """The server's answer is not the HTTP/1.1 it should be (or it closed mid-reply)."""


class _Connection:
    """One kept-alive connection to the endpoint."""

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.reader = reader
        self.writer = writer

    def close(self) -> None:
        self.writer.close()


class HttpChatEndpoint:
    """``POST <base url>/v1/chat/completions``; the idle kept-alive connections are reused, one
    per client in flight."""

    PATH: ClassVar[str] = "/v1/chat/completions"

    def __init__(self, base_url: str, api_key: str = "", *, mode: str = "",
                 timeout_s: float = 600.0) -> None:
        """``api_key``: sent as a bearer token; ``mode``: the ``X-Omnia-Mode`` header;
        ``timeout_s``: the longest any one step (connecting, a line) may take."""
        parts = urlsplit(base_url)
        self._https = parts.scheme == "https"
        self._host = parts.hostname or "127.0.0.1"
        self._port = parts.port or (443 if self._https else 80)
        self._path = parts.path.rstrip("/") + self.PATH
        self._timeout = timeout_s
        self._headers = {"Host": parts.netloc or self._host,
                         "Content-Type": "application/json", "Accept": "text/event-stream",
                         # no compression: a gzipped stream would hold tokens back in its buffer
                         "Accept-Encoding": "identity",
                         "User-Agent": f"omnia-infer-bench/{omnia_infer.__version__}"}
        if api_key:
            self._headers["Authorization"] = f"Bearer {api_key}"
        if mode:
            self._headers[MODE_HEADER] = mode
        self._idle: list[_Connection] = []

    async def open(self, body: bytes, headers: Mapping[str, str]) -> ChatReply:
        """Raises ``ValueError`` when a header name or value holds a CR or an LF (it would end
        the header early and smuggle in another)."""
        sent = {**self._headers, **headers, "Content-Length": str(len(body))}
        for name, value in sent.items():
            if any(c in name or c in value for c in "\r\n"):
                raise ValueError(f"a CR or LF in the {name.strip()!r} header")
        connection = self._idle.pop() if self._idle else None
        if connection is not None:
            try:
                return await self._send(connection, body, sent)
            except (ConnectionError, HttpProtocolError, asyncio.IncompleteReadError):
                pass  # the kept-alive socket had gone stale: once more, on a new one
        return await self._send(await self._connect(), body, sent)

    async def _connect(self) -> _Connection:
        context = ssl.create_default_context() if self._https else None
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(self._host, self._port, ssl=context,
                                        limit=_LINE_LIMIT), self._timeout)
        except asyncio.TimeoutError:
            raise TimeoutError(f"no connection to {self._host}:{self._port} within "
                               f"{self._timeout:g}s") from None
        return _Connection(reader, writer)

    async def _send(self, connection: _Connection, body: bytes,
                    headers: Mapping[str, str]) -> ChatReply:
        try:
            head = f"POST {self._path} HTTP/1.1\r\n" + "".join(
                f"{name}: {value}\r\n" for name, value in headers.items()) + "\r\n"
            connection.writer.write(head.encode("latin-1") + body)
            await connection.writer.drain()
            status, reply_headers = await self._head(connection)
        except BaseException:
            connection.close()
            raise
        state = {"done": False}

        async def lines() -> AsyncIterator[bytes]:
            async for line in self._body(connection, reply_headers):
                yield line
            state["done"] = True

        def close() -> None:
            if state["done"] and reply_headers.get("connection", "").lower() != "close":
                self._idle.append(connection)  # read to its end: reusable
            else:
                connection.close()  # left unread: the connection cannot be reused

        return ChatReply(status, reply_headers, lines(), close)

    async def _line(self, connection: _Connection) -> bytes:
        try:
            line = await asyncio.wait_for(connection.reader.readline(), self._timeout)
        except asyncio.TimeoutError:
            raise TimeoutError(f"no answer within {self._timeout:g}s") from None
        except ValueError as exc:  # a line past the limit
            raise HttpProtocolError(str(exc)) from None
        return line

    async def _head(self, connection: _Connection) -> tuple[int, dict[str, str]]:
        status_line = await self._line(connection)
        if not status_line:
            raise HttpProtocolError("the server closed the connection without answering")
        parts = status_line.decode("latin-1").split(" ", 2)
        if len(parts) < 2 or not parts[0].startswith("HTTP/") or not parts[1].isdigit():
            raise HttpProtocolError(f"not an HTTP status line: {status_line[:80]!r}")
        headers: dict[str, str] = {}
        while (line := await self._line(connection)) not in (b"\r\n", b"\n"):
            if not line:
                raise HttpProtocolError("the server closed the connection mid-headers")
            name, _, value = line.decode("latin-1").partition(":")
            headers[name.strip().lower()] = value.strip()
        return int(parts[1]), headers

    async def _body(self, connection: _Connection,
                    headers: Mapping[str, str]) -> AsyncIterator[bytes]:
        """The reply's body, one line at a time, as each arrives."""
        if headers.get("transfer-encoding", "").lower() == "chunked":
            pending = b""
            while (size_line := await self._line(connection)):
                try:
                    size = int(size_line.split(b";")[0].strip(), 16)
                except ValueError:
                    raise HttpProtocolError(f"not a chunk size: {size_line[:40]!r}") from None
                if size == 0:
                    while await self._line(connection) not in (b"\r\n", b"\n", b""):
                        pass  # trailers
                    if pending:
                        yield pending
                    return
                chunk = await self._exactly(connection, size)
                await self._exactly(connection, 2)  # the chunk's own CRLF
                pending += chunk
                *whole, pending = pending.split(b"\n")
                for line in whole:
                    yield line + b"\n"
            raise HttpProtocolError("the server closed the connection mid-reply")
        length = headers.get("content-length")
        try:
            remaining = int(length) if length is not None else None
        except ValueError:
            raise HttpProtocolError(f"not a content length: {length[:40]!r}") from None
        pending = b""
        while remaining is None or remaining > 0:
            data = await self._some(connection, remaining)
            if not data:
                if remaining is not None:
                    raise HttpProtocolError("the server closed the connection mid-reply")
                break
            if remaining is not None:
                remaining -= len(data)
            pending += data
            *whole, pending = pending.split(b"\n")
            for line in whole:
                yield line + b"\n"
        if pending:
            yield pending

    async def _some(self, connection: _Connection, most: Optional[int]) -> bytes:
        """What has arrived of the body, at most ``most`` bytes (any amount when None)."""
        try:
            return await asyncio.wait_for(connection.reader.read(min(most or 65536, 65536)),
                                          self._timeout)
        except asyncio.TimeoutError:
            raise TimeoutError(f"no answer within {self._timeout:g}s") from None

    async def _exactly(self, connection: _Connection, size: int) -> bytes:
        try:
            return await asyncio.wait_for(connection.reader.readexactly(size), self._timeout)
        except asyncio.TimeoutError:
            raise TimeoutError(f"no answer within {self._timeout:g}s") from None
        except asyncio.IncompleteReadError:
            raise HttpProtocolError("the server closed the connection mid-reply") from None

    def close(self) -> None:
        """Let go of every idle connection."""
        for connection in self._idle:
            connection.close()
        self._idle.clear()

