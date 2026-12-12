"""``ReplicaSender``: a gateway worker process sends each admitted request to its replica itself
(D3): straight to the engine's loopback port, or through the node agent's proxy for a run on
another machine, with the grant's headers. What reaches the engine, and how a reply is read, is
what ``Worker.send`` does in one process: the same headers dropped (``ForwardedRequest``), the
model rewritten, a streamed reply passed on as it comes, any other read whole.

A request that never reached the engine (a connection refused, or a proxy's unsent marker) is
:class:`NotDelivered`: the worker releases it unsent, and may send it again.

Holds: ``NotDelivered`` and ``ReplicaSender``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Mapping, Optional, Union

import httpx

from omnia_infer.inference.serving.replicas.forwarding import ForwardedRequest

if TYPE_CHECKING:
    import ssl

    from omnia_infer.inference.serving.gateway.messages import Admitted


class NotDelivered(Exception):
    """Nothing of the request reached the engine; ``unreachable``: its node's proxy could not
    be reached at all."""

    def __init__(self, message: str, *, unreachable: bool = False) -> None:
        super().__init__(message)
        self.unreachable = unreachable


class ReplicaSender:
    """One client to this machine's engines, one to other machines' proxies."""

    #: A node proxy's word that nothing reached the engine (``omnia.agent.v1``'s
    #: ``X-Omnia-Unsent``; pinned equal by the sender's test).
    UNSENT_HEADER: ClassVar[str] = "X-Omnia-Unsent"

    def __init__(self, *, verify: Union["ssl.SSLContext", bool] = True,
                 transport: Optional[httpx.AsyncBaseTransport] = None) -> None:
        """``verify``: what a node proxy's certificate is checked against; ``transport``: what
        carries the requests (a test's; the network's when None)."""
        self._local = httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=10.0),
                                        transport=transport)
        self._nodes = httpx.AsyncClient(verify=verify, trust_env=False,
                                        timeout=httpx.Timeout(600.0, connect=5.0),
                                        transport=transport)

    async def send(self, grant: "Admitted", model: str, method: str, path: str, body: bytes,
                   headers: Mapping[str, str]) -> httpx.Response:
        """One request to ``grant``'s replica: a streamed reply as it begins, any other whole.

        Raises:
            NotDelivered: nothing of it reached the engine.
            httpx.HTTPError: the send failed once it may have.
        """
        forwarded = httpx.Headers(ForwardedRequest.headers(headers))
        client = self._local
        if grant.proxied:
            for name, value in grant.headers.items():
                forwarded[name] = value
            client = self._nodes
        request = client.build_request(method, grant.base_url + path,
                                       content=ForwardedRequest.body(body, model),
                                       headers=forwarded)
        replica = grant.key.rpartition("/")[0] or grant.key
        try:
            response = await client.send(request, stream=True)
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise NotDelivered(f"{replica} refused it: {exc!r}",
                               unreachable=grant.proxied) from exc
        if grant.proxied and response.headers.get(self.UNSENT_HEADER) == "1":
            await response.aclose()
            raise NotDelivered(f"{replica} refused it: its node did not forward the request "
                               f"({response.status_code})")
        if "text/event-stream" in response.headers.get("content-type", ""):
            return response
        try:
            await response.aread()
        finally:
            await response.aclose()
        return response

    async def post(self, base_url: str, path: str, body: bytes,
                   headers: Mapping[str, str]) -> httpx.Response:
        """One request to an engine on this machine, read whole (the router's ``/tokenize``)."""
        response = await self._local.post(base_url + path, content=body, headers=dict(headers))
        await response.aclose()
        return response

    async def aclose(self) -> None:
        await self._local.aclose()
        await self._nodes.aclose()
