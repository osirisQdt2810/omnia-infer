"""``ReplicaSender``: one request sent to the replica it has a place in: straight to the engine's
loopback port, or through its node agent's proxy. What the engine sees of it, and how its reply is
read, is written here once, for one process and for a gateway worker.

A request that never reached the engine (a connection refused, or a proxy's unsent marker) is
:class:`NotDelivered`: it may be sent again, by who sent it. Any other failure may have come after
the engine read it.

Holds: ``NotDelivered`` and ``ReplicaSender``.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, ClassVar, Mapping

import httpx

from omnia_infer.client.schemas.values import MODE_HEADER
from omnia_infer.core.contracts.agent.protocol import UNSENT_HEADER
from omnia_infer.core.telemetry import REQUEST_ID_HEADER

if TYPE_CHECKING:
    from omnia_infer.core.contracts.admission.grant import Target
    from omnia_infer.gateway.pipeline.exchange import UpstreamCall


class NotDelivered(Exception):
    """Nothing of the request reached the engine; ``unreachable``: its node's proxy could not
    be reached at all."""

    def __init__(self, message: str, *, unreachable: bool = False) -> None:
        super().__init__(message)
        self.unreachable = unreachable


class ReplicaSender:
    #: Hop-by-hop headers (RFC 7230 §6.1), plus ``Host`` and ``Content-Length``: framing of the
    #: INBOUND request, never to be replayed onto the outbound one. httpx computes its own
    #: Content-Length from the (possibly rewritten, so differently sized) body; Host/Connection
    #: belong to the client's own connection, not this loopback one to the replica. The mode
    #: header is the gateway's own: it chose this replica, and an engine never sees it. Nor does
    #: an engine, or a node, ever see the caller's credentials: its gateway token was checked
    #: here, and is no one else's to read (0.14; before, it reached a loopback engine, which
    #: never used it). Names are compared lowercased.
    DROP_HEADERS: ClassVar[frozenset] = frozenset({
        "content-length", "host", "connection", "keep-alive", "proxy-authenticate",
        "proxy-authorization", "te", "trailer", "transfer-encoding", "upgrade",
        "authorization", "cookie", "x-api-key", MODE_HEADER.lower()})

    @classmethod
    def headers(cls, headers: Mapping[str, str], target: "Target",
                request_id: str = "") -> list[tuple[str, str]]:
        """``headers`` without those an engine never sees, in their order; then the request's own
        id and ``target``'s, each in place of any of its name, whatever the case: one
        ``Authorization``, the node's."""
        ours = {**({REQUEST_ID_HEADER: request_id} if request_id else {}), **target.headers}
        replaced = {name.lower() for name in ours}
        return [*((name, value) for name, value in headers.items()
                  if name.lower() not in cls.DROP_HEADERS and name.lower() not in replaced),
                *ours.items()]

    @staticmethod
    def body(body: bytes, model_id: str) -> bytes:
        """Set the request's ``model`` to ``model_id``, the replica's own: an unknown id reaches
        the engine under a name it knows, instead of the engine's own 404. Anything but a JSON
        object is sent as it came."""
        if not model_id or body[:256].lstrip()[:1] != b"{":
            return body
        try:
            payload = json.loads(body)
        except ValueError:
            return body
        if not isinstance(payload, dict):
            return body
        payload["model"] = model_id
        return json.dumps(payload).encode()

    @classmethod
    async def send(cls, target: "Target", model: str, call: "UpstreamCall",
                   request_id: str = "") -> httpx.Response:
        """``call``, for ``model``, sent to ``target``: a streamed reply as it begins, any other
        whole. ``request_id``: the id its engine is to know it by (vLLM adopts it).

        Raises:
            NotDelivered: nothing of it reached the engine.
            httpx.HTTPError: the send failed once it may have.
        """
        request = target.client.build_request(
            call.method, target.base_url + call.path, content=cls.body(call.body, model),
            headers=cls.headers(call.headers, target, request_id))
        try:
            response = await target.client.send(request, stream=True)
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise NotDelivered(repr(exc), unreachable=target.proxied) from exc
        if target.proxied and response.headers.get(UNSENT_HEADER) == "1":
            await response.aclose()
            raise NotDelivered(f"its node did not forward the request ({response.status_code})")
        if cls.streams(response):
            return response
        try:
            await response.aread()
        finally:
            await response.aclose()
        return response

    @staticmethod
    def streams(response: httpx.Response) -> bool:
        """Whether ``response`` is server-sent events, passed on piece by piece."""
        return "text/event-stream" in response.headers.get("content-type", "")
