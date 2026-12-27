"""``ForwardedRequest``: what of a client's request reaches an engine, the same wherever it is sent
from (the coordinator's own ``Replica.send``, or a gateway worker process's ``ReplicaSender``,
0.18). Pure: no I/O, no httpx.
"""

from __future__ import annotations

import json
from typing import ClassVar, Mapping

from omnia_infer.client.schemas.values import MODE_HEADER


class ForwardedRequest:
    """The headers a request keeps on its way to an engine, and its body there."""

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
    def headers(cls, headers: Mapping[str, str]) -> list[tuple[str, str]]:
        """``headers`` without those an engine never sees, in their order."""
        return [(k, v) for k, v in headers.items() if k.lower() not in cls.DROP_HEADERS]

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
