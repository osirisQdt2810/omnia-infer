"""Where a benchmark's requests go: an OpenAI-compatible chat endpoint, read line by line.

Holds: ``ChatReply`` (a reply's status, headers and lines as they arrive), ``ChatEndpoint`` (the
one call a run makes, so a test can stand in for the network) and ``HttpChatEndpoint`` (stdlib
``http.client``).

``http.client``'s ``readline()`` hands over each line the moment it arrives; the vendored
client's transport reads 8 KiB blocks, which would hide the time of each token.
"""

from __future__ import annotations

import dataclasses
import http.client
import threading
from typing import Callable, ClassVar, Iterator, Mapping, Protocol
from urllib.parse import urlsplit

from omnia_infer.client.schemas.values import MODE_HEADER


@dataclasses.dataclass
class ChatReply:
    status: int
    #: Header names in lower case.
    headers: Mapping[str, str]
    lines: Iterator[bytes]
    #: Called once the reply is read, or given up on.
    close: Callable[[], None]


class ChatEndpoint(Protocol):
    def open(self, body: bytes, headers: Mapping[str, str]) -> ChatReply:
        """Send one chat request; its reply, before its body is read.

        Raises:
            OSError: it could not be sent (refused, reset, timed out).
        """
        ...


class HttpChatEndpoint:
    """``POST <base url>/v1/chat/completions`` over one kept-alive connection per thread."""

    PATH: ClassVar[str] = "/v1/chat/completions"

    def __init__(self, base_url: str, api_key: str = "", *, mode: str = "",
                 timeout_s: float = 600.0) -> None:
        """``api_key``: sent as a bearer token; ``mode``: the ``X-Omnia-Mode`` header."""
        parts = urlsplit(base_url)
        self._https = parts.scheme == "https"
        self._host = parts.hostname or "127.0.0.1"
        self._port = parts.port
        self._path = parts.path.rstrip("/") + self.PATH
        self._timeout = timeout_s
        self._headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        if api_key:
            self._headers["Authorization"] = f"Bearer {api_key}"
        if mode:
            self._headers[MODE_HEADER] = mode
        self._local = threading.local()

    def open(self, body: bytes, headers: Mapping[str, str]) -> ChatReply:
        sent = {**self._headers, **headers}
        reused = getattr(self._local, "connection", None) is not None
        try:
            response = self._send(body, sent)
        except (http.client.RemoteDisconnected, ConnectionResetError, ConnectionAbortedError,
                BrokenPipeError):  # Windows says aborted where POSIX says reset
            self._drop()
            if not reused:
                raise
            response = self._send(body, sent)  # the kept-alive socket had gone stale: once more
        connection = self._local.connection

        def close() -> None:
            if not response.isclosed():  # left unread: the connection cannot be reused
                response.close()
                if getattr(self._local, "connection", None) is connection:
                    self._drop()

        return ChatReply(response.status, {k.lower(): v for k, v in response.getheaders()},
                         iter(response.readline, b""), close)

    def _send(self, body: bytes, headers: Mapping[str, str]) -> http.client.HTTPResponse:
        connection = getattr(self._local, "connection", None)
        if connection is None:
            kind = http.client.HTTPSConnection if self._https else http.client.HTTPConnection
            connection = kind(self._host, self._port, timeout=self._timeout)
            self._local.connection = connection
        try:
            connection.request("POST", self._path, body=body, headers=dict(headers))
            return connection.getresponse()
        except BaseException:
            self._drop()
            raise

    def _drop(self) -> None:
        connection = getattr(self._local, "connection", None)
        self._local.connection = None
        if connection is not None:
            connection.close()
