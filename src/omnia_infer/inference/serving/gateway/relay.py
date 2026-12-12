"""``SupervisorRelay``: every request a gateway worker does not serve itself (``/admin``,
``/metrics``, ``GET /v1/models``, the docs) passed on to its supervisor's own app and its answer
passed back, chunk by chunk. A raw ASGI callable over one HTTP client to loopback: no framework,
no middleware of the worker's (the supervisor's guard, lockout and telemetry see the request
exactly as one process would).

The client's own ``X-Forwarded-For`` is passed on untouched, so the supervisor reads the same
client a single process would; only where the client sent none is one added, the address the
worker accepted it from. Hop-by-hop headers are dropped both ways; the answer's ``date`` and
``server`` are the worker's own server's. A supervisor that cannot be reached is answered
``502``; a client that goes away closes the supervisor's answer at once.

Holds: ``SupervisorRelay``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from typing import AsyncIterator, Awaitable, Callable, ClassVar, Optional

import httpx

from omnia_infer.client.errors import ErrorBody, ErrorCode, ErrorDetail

_LOG = logging.getLogger(__name__)
Receive = Callable[[], Awaitable[dict]]
Send = Callable[[dict], Awaitable[None]]


class SupervisorRelay:
    """Passes requests on to the supervisor at ``admin_url``."""

    #: Hop-by-hop headers (RFC 7230 §6.1) and the framing httpx and the servers redo.
    HOP: ClassVar[frozenset[str]] = frozenset({
        "connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te",
        "trailer", "transfer-encoding", "upgrade", "content-length"})
    #: What the worker's own server adds to every answer.
    OWN: ClassVar[frozenset[str]] = frozenset({"date", "server"})

    def __init__(self, admin_url: str, *,
                 transport: Optional[httpx.AsyncBaseTransport] = None) -> None:
        self._base = admin_url.rstrip("/")
        self._client = httpx.AsyncClient(trust_env=False, transport=transport,
                                         timeout=httpx.Timeout(None, connect=5.0))

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __call__(self, scope: dict, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return
        request = self._client.build_request(
            scope["method"], self._url(scope), headers=self._headers(scope),
            content=self._body(receive))
        try:
            upstream = await self._client.send(request, stream=True)
        except httpx.HTTPError as exc:
            _LOG.warning("the supervisor did not answer a relayed request: %s", exc)
            await self._unanswered(send)
            return
        await self._relay(upstream, receive, send)

    def _url(self, scope: dict) -> str:
        query = scope.get("query_string", b"").decode("latin-1")
        return self._base + scope["path"] + (f"?{query}" if query else "")

    def _headers(self, scope: dict) -> list[tuple[str, str]]:
        """The client's headers, hop-by-hop ones aside; ``X-Forwarded-For`` added only where
        the client sent none."""
        headers = [(k.decode("latin-1"), v.decode("latin-1"))
                   for k, v in scope.get("headers", ()) if k.decode("latin-1").lower()
                   not in self.HOP]
        client = scope.get("client")
        if client and not any(k.lower() == "x-forwarded-for" for k, _v in headers):
            headers.append(("x-forwarded-for", client[0]))
        return headers

    @staticmethod
    async def _body(receive: Receive) -> AsyncIterator[bytes]:
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            yield message.get("body", b"")
            if not message.get("more_body", False):
                return

    async def _relay(self, upstream: httpx.Response, receive: Receive, send: Send) -> None:
        """Pass ``upstream`` on chunk by chunk; close it the moment the client goes away."""

        dropped = (self.HOP - {"content-length"}) | self.OWN

        async def stream() -> None:
            await send({"type": "http.response.start", "status": upstream.status_code,
                        "headers": [(k.encode("latin-1"), v.encode("latin-1"))
                                    for k, v in upstream.headers.multi_items()
                                    if k.lower() not in dropped]})
            async for chunk in upstream.aiter_raw():
                await send({"type": "http.response.body", "body": chunk, "more_body": True})
            await send({"type": "http.response.body", "body": b"", "more_body": False})

        relaying = asyncio.ensure_future(stream())
        watching = asyncio.ensure_future(self._gone(receive))
        try:
            await asyncio.wait({relaying, watching}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in (relaying, watching):
                task.cancel()
            for task in (relaying, watching):
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
            await upstream.aclose()

    @staticmethod
    async def _gone(receive: Receive) -> None:
        """Until the client goes away (its body was read already)."""
        while (await receive())["type"] != "http.disconnect":
            pass

    @staticmethod
    async def _unanswered(send: Send) -> None:
        body = json.dumps(ErrorBody(ErrorDetail(
            "the gateway's supervisor did not answer; try again shortly",
            ErrorCode.INTERNAL_ERROR)).to_dict()).encode()
        await send({"type": "http.response.start", "status": 502,
                    "headers": [(b"content-type", b"application/json"),
                                (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body, "more_body": False})

