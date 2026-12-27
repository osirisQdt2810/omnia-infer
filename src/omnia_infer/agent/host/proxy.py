"""``ReplicaProxy``: a node agent's data port (§5.3). The gateway never reaches an engine on another
machine: it sends each request here, with the epoch's data token and ``X-Omnia-Replica: <replica
id>/<generation>``, and the proxy passes it to that run's engine on loopback and streams the
answer back, chunk by chunk.

``503`` with ``X-Omnia-Unsent: 1`` says that nothing reached an engine: the run is not this
agent's current one, or not running, or its engine refused the connection. The gateway may send
such a request again, as it does after a refused loopback connection. Anything after the engine
took the request is passed on as it is, never retried. When the gateway goes away mid-answer,
the engine's response is closed at once, so the engine stops generating.

A request must carry exactly one ``Authorization``; two are refused (``401``), whichever is the
token. A raw ASGI callable: no framework, one HTTP client to loopback (no proxy from the
environment).
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import logging
from typing import TYPE_CHECKING, Any, Awaitable, Callable, ClassVar, Optional

import httpx

from omnia_infer.core.contracts.agent.protocol import (
    ENGINE_CONNECTION_HEADER,
    REPLICA_HEADER,
    UNSENT_HEADER,
)

if TYPE_CHECKING:
    from omnia_infer.agent.host.book import ReplicaBook
    from omnia_infer.core.contracts.agent.supervising import ReplicaProcess

_LOG = logging.getLogger(__name__)
Receive = Callable[[], Awaitable[dict]]
Send = Callable[[dict], Awaitable[None]]


class ReplicaProxy:
    """Serves the runs ``book`` holds, to a caller with the data token ``token()`` returns
    (none before the agent's first registration: everything is refused)."""

    #: Hop-by-hop headers (RFC 7230 §6.1), and the framing httpx and the server redo.
    HOP: ClassVar[frozenset[str]] = frozenset({
        "connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te",
        "trailer", "transfer-encoding", "upgrade", "host", "content-length"})
    #: Not forwarded to an engine: the gateway's credential for this proxy, the run's name, and
    #: what it says of the connection to the engine.
    OURS: ClassVar[frozenset[str]] = frozenset({
        "authorization", REPLICA_HEADER.lower(), ENGINE_CONNECTION_HEADER.lower()})

    def __init__(self, book: "ReplicaBook", token: Callable[[], str], *,
                 connect_timeout: float = 5.0) -> None:
        self._book = book
        self._token = token
        self._client = httpx.AsyncClient(trust_env=False,
                                         timeout=httpx.Timeout(None, connect=connect_timeout))

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __call__(self, scope: dict, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            await self._lifespan(receive, send)
            return
        if scope["type"] != "http":
            return
        pairs = [(k.decode("latin-1").lower(), v.decode("latin-1"))
                 for k, v in scope.get("headers", [])]
        headers = dict(pairs)
        credentials = [v for k, v in pairs if k == "authorization"]
        # One Authorization, the data token: a second one is a request no gateway sends.
        if len(credentials) != 1 or not self._authorised(credentials[0]):
            await self._answer(send, 401, "a valid data token is required")
            return
        process = self._run(headers.get(REPLICA_HEADER.lower(), ""))
        if process is None:
            await self._answer(send, 503, "no such run here", unsent=True)
            return
        body = await self._body(receive)
        # The run may have ended while the body came in, and its port gone to another
        # listener: it is looked up again, and must be the same process on the same port.
        if self._run(headers.get(REPLICA_HEADER.lower(), "")) is not process \
                or not process.running:
            await self._answer(send, 503, "the run ended", unsent=True)
            return
        forwarded = [(k, v) for k, v in headers.items()
                     if k not in self.HOP and k not in self.OURS]
        if headers.get(ENGINE_CONNECTION_HEADER.lower()) == "close":
            forwarded.append(("connection", "close"))
        request = self._client.build_request(scope["method"], self._url(process.port, scope),
                                             content=body, headers=forwarded)
        # The caller may leave before the engine answers at all: watched from now on, so the
        # engine's request is closed then too, not only once its answer has begun.
        watching = asyncio.ensure_future(self._gone(receive))
        sending = asyncio.ensure_future(self._client.send(request, stream=True))
        try:
            await asyncio.wait({sending, watching}, return_when=asyncio.FIRST_COMPLETED)
            if not sending.done():
                _LOG.info("a caller left before its answer began; the engine's request is "
                          "closed")
                return
            upstream = sending.result()
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            await self._answer(send, 503, f"the engine is not answering: {exc}", unsent=True)
            return
        except httpx.HTTPError as exc:
            await self._answer(send, 502, f"the engine failed: {type(exc).__name__}")
            return
        finally:
            if not sending.done() or sending.cancelled() or sending.exception() is not None:
                await self._stop(sending, watching)
        await self._relay(upstream, watching, send)

    @staticmethod
    async def _gone(receive: Receive) -> None:
        """Until the caller goes away."""
        while (await receive())["type"] != "http.disconnect":
            pass

    @staticmethod
    async def _stop(*tasks: asyncio.Future) -> None:
        for task in tasks:
            task.cancel()
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

    def _authorised(self, authorization: str) -> bool:
        token = self._token()
        scheme, _, presented = authorization.partition(" ")
        return bool(token) and scheme.lower() == "bearer" and hmac.compare_digest(
            presented.strip().encode(), token.encode())

    def _run(self, named: str) -> Optional["ReplicaProcess"]:
        """The process of run ``<replica id>/<generation>``, if it is the current one and runs."""
        replica_id, _, generation = named.rpartition("/")
        if not replica_id or not generation.isdigit() \
                or self._book.generation(replica_id) != int(generation):
            return None
        process = self._book.process(replica_id)
        return process if process is not None and process.running else None

    @staticmethod
    def _url(port: int, scope: dict) -> str:
        query = scope.get("query_string", b"").decode("latin-1")
        return f"http://127.0.0.1:{port}{scope['path']}" + (f"?{query}" if query else "")

    @staticmethod
    async def _body(receive: Receive) -> bytes:
        chunks = []
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                break
            chunks.append(message.get("body", b""))
            if not message.get("more_body", False):
                break
        return b"".join(chunks)

    async def _relay(self, upstream: httpx.Response, watching: asyncio.Future,
                     send: Send) -> None:
        """Pass ``upstream`` on chunk by chunk; close it the moment ``watching`` sees the caller
        go away."""
        async def stream() -> None:
            await send({"type": "http.response.start", "status": upstream.status_code,
                        "headers": [(k.encode("latin-1"), v.encode("latin-1"))
                                    for k, v in upstream.headers.multi_items()
                                    if k.lower() not in self.HOP - {"content-length"}]})
            async for chunk in upstream.aiter_raw():
                await send({"type": "http.response.body", "body": chunk, "more_body": True})
            await send({"type": "http.response.body", "body": b"", "more_body": False})

        relaying = asyncio.ensure_future(stream())
        try:
            await asyncio.wait({relaying, watching}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            await self._stop(relaying, watching)
            await upstream.aclose()
        if relaying.cancelled() or relaying.exception() is not None:
            _LOG.info("a caller left before its answer ended; the engine's response is closed")

    @staticmethod
    async def _answer(send: Send, status: int, message: str, *, unsent: bool = False) -> None:
        body = ('{"error": {"message": "%s"}}' % message.replace('"', "'")).encode()
        headers: list[tuple[bytes, bytes]] = [(b"content-type", b"application/json"),
                                              (b"content-length", str(len(body)).encode())]
        if unsent:
            headers.append((UNSENT_HEADER.lower().encode(), b"1"))
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": body, "more_body": False})

    async def _lifespan(self, receive: Receive, send: Send) -> None:
        while True:
            message: Any = await receive()
            if message["type"] == "lifespan.startup":
                await send({"type": "lifespan.startup.complete"})
            elif message["type"] == "lifespan.shutdown":
                await send({"type": "lifespan.shutdown.complete"})
                return
