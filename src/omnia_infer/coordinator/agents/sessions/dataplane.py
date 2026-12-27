"""The gateway's way to another machine's replicas: through that node agent's proxy (§5.3), never
to an engine's port, over TLS verified against the operator's CA, with the node's data token for
the epoch. One HTTP client per node; a node whose proxy cannot be connected to
:attr:`NodeRoutes.unreachable_to_lose` times in a row, with no answer between, is lost
(``unreachable``), as a lease that runs out is, and its client is closed: a request it held on
a connection that went quiet with the node fails now (it had been sent: it is never sent again)
instead of after the read timeout.

Holds: ``NodeTarget`` (one run's door on its node: a ``ReplicaTarget``), ``NodeRoutes``.
"""

from __future__ import annotations

import asyncio
import logging
import ssl
from typing import TYPE_CHECKING, Callable, ClassVar, Mapping, Union

import httpx

from omnia_infer.core.contracts.agent.protocol import REPLICA_HEADER

if TYPE_CHECKING:
    from omnia_infer.coordinator.agents.sessions.session import AgentSession
    from omnia_infer.core.contracts.agent.messages import LoadOrder

_LOG = logging.getLogger(__name__)
Verify = Union[ssl.SSLContext, bool]
#: A request may stream for long; connecting to a node must not.
_TIMEOUT = httpx.Timeout(600.0, connect=5.0)


class NodeTarget:
    """Where one run's requests go: its node's proxy, named by ``<replica id>/<generation>``,
    with the session's data token."""

    def __init__(self, routes: NodeRoutes, client: httpx.AsyncClient, session: "AgentSession",
                 order: "LoadOrder") -> None:
        self.client = client
        self._routes = routes
        self._node, self._epoch = session.node, session.epoch
        self._base = session.data_url.rstrip("/")
        self._headers = {"Authorization": f"Bearer {session.data_token}",
                         REPLICA_HEADER: f"{order.replica_id}/{order.generation}"}

    def url(self, path: str) -> str:
        return self._base + path

    def headers(self) -> Mapping[str, str]:
        return self._headers

    def reached(self) -> None:
        self._routes.reached(self._node, self._epoch)

    def unreachable(self) -> None:
        self._routes.unreachable(self._node, self._epoch)


class NodeRoutes:
    """One client per node (no proxy from the environment), and the count of connections to it
    that failed in a row, per epoch."""

    #: Failed connections in a row, with no answer between, after which a node is lost.
    unreachable_to_lose: ClassVar[int] = 3

    def __init__(self, *, verify: Verify, on_unreachable: Callable[[str, int], None],
                 timeout: httpx.Timeout = _TIMEOUT) -> None:
        """``verify``: the nodes' certificates are checked against it (an SSL context made from
        ``[nodes] ca``, or True for the system's store); ``on_unreachable(node, epoch)``: once,
        when a node's epoch reaches :attr:`unreachable_to_lose`."""
        self._verify = verify
        self._on_unreachable = on_unreachable
        self._timeout = timeout
        self._clients: dict[str, httpx.AsyncClient] = {}
        #: node -> (epoch, failed connections in a row in it).
        self._misses: dict[str, tuple[int, int]] = {}
        #: Clients being closed, kept until they are.
        self._closing: set[asyncio.Task] = set()

    @staticmethod
    def context(ca: str) -> Verify:
        """What the nodes' certificates are checked against: ``ca``'s, or the system's ("")."""
        return ssl.create_default_context(cafile=ca) if ca else True

    def target(self, session: "AgentSession", order: "LoadOrder") -> NodeTarget:
        held = self._misses.get(session.node)
        if held is None or session.epoch > held[0]:
            # A newer epoch's first run: an older one's late failures count for nothing, and
            # never close the client this one now shares.
            self._misses[session.node] = (session.epoch, 0)
        client = self._clients.get(session.node)
        if client is None:
            client = httpx.AsyncClient(verify=self._verify, trust_env=False,
                                       timeout=self._timeout)
            self._clients[session.node] = client
        return NodeTarget(self, client, session, order)

    def reached(self, node: str, epoch: int) -> None:
        held, _count = self._misses.get(node, (epoch, 0))
        if epoch >= held:
            self._misses[node] = (epoch, 0)

    def unreachable(self, node: str, epoch: int) -> None:
        held, count = self._misses.get(node, (epoch, 0))
        if epoch < held:
            return  # an older epoch's run: its session is gone already
        count = count + 1 if epoch == held else 1
        self._misses[node] = (epoch, count)
        if count == self.unreachable_to_lose:
            _LOG.warning("node %s: its proxy could not be reached %d times in a row", node,
                         count)
            self._drop(node)
            self._on_unreachable(node, epoch)

    def _drop(self, node: str) -> None:
        """Close ``node``'s client in the background; the next target makes a new one."""
        client = self._clients.pop(node, None)
        if client is not None:
            task = asyncio.ensure_future(client.aclose())
            self._closing.add(task)
            task.add_done_callback(self._closing.discard)

    async def aclose(self) -> None:
        clients, self._clients = list(self._clients.values()), {}
        for client in clients:
            await client.aclose()
        await asyncio.gather(*self._closing, return_exceptions=True)
