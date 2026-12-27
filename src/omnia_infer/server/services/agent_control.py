"""``AgentControl``: the agent protocol's calls as a coordinator's control listener serves them:
the caller identified by its credential, each body read as its v1 message, the directory asked
(with the node the credential names), and the reply written as proto3 JSON. No FastAPI here: the
listener only carries bytes in and a body out.

Two listeners, two kinds of credential: this host's agents (``serve --agents per-gpu``) present
the run's secret (:class:`RunSecret`), compared in constant time; other machines' agents present
a node token (:class:`NodeTokens`), whose name is the node. The run-secret listener also serves
the route table's ``Watch`` (``omnia.routing.v1``, D20) once given its source
(:meth:`AgentControl.serve_routes`), and under tenancy the quota ledger's ``Lease``
(``omnia.quota.v1``, D24; :meth:`AgentControl.serve_quota`); a node's credential is never let
call either. Both listeners take the agents' KV events (``omnia.kv.v1``, D25;
:meth:`AgentControl.serve_kv`), each agent's only for the replicas on its own node. With gateway
workers and no agent processes (0.18) the run-secret listener has no directory: it serves the
route table and the quota leases to the workers, and no agent call.

Holds: ``AgentDenied`` (a refusal, in the Connect error shape), ``AgentCredentials``,
``RunSecret``, ``NodeTokens``, ``AgentControl``.
"""

from __future__ import annotations

import hmac
from typing import TYPE_CHECKING, Any, Awaitable, Callable, ClassVar, Optional, Protocol

from omnia_infer.core.wire import WireError
from omnia_infer.inference.agents.coordinator import AgentRefused
from omnia_infer.inference.agents.protocol import (
    AGENT_WIRE,
    AgentPaths,
    CommandPoll,
    Registration,
    Report,
)
from omnia_infer.inference.engines.kv.events import KV_WIRE, KvAck, KvEventBatch, KvPaths
from omnia_infer.inference.serving.quota.terms import QUOTA_WIRE, LeaseRequest, QuotaPaths
from omnia_infer.inference.serving.routing.table.routes import (
    ROUTING_WIRE,
    RoutePaths,
    WatchRequest,
)

if TYPE_CHECKING:
    from omnia_infer.inference.agents.coordinator import AgentDirectory
    from omnia_infer.inference.serving.kv_feed import KvFeed
    from omnia_infer.inference.serving.ledger import QuotaLedger
    from omnia_infer.inference.serving.routing.table.source import RouteTableSource
    from omnia_infer.server.services.tenancy.tokens import TokenStore


class AgentDenied(Exception):
    """A call refused: its HTTP status, and its Connect error ``code`` and message."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message

    def body(self) -> dict:
        """The Connect error body: ``{"code": ..., "message": ...}``."""
        return {"code": self.code, "message": self.message}

    @classmethod
    def not_found(cls, path: str) -> AgentDenied:
        return cls(404, "not_found", f"{path} is not a call of this coordinator")

    @classmethod
    def unauthenticated(cls) -> AgentDenied:
        return cls(401, "unauthenticated", "a valid agent secret is required")

    @classmethod
    def refused(cls, exc: AgentRefused) -> AgentDenied:
        return cls(403, "permission_denied", str(exc))


def _bearer(authorization: str) -> str:
    scheme, _, token = authorization.partition(" ")
    return token.strip() if scheme.lower() == "bearer" else ""


class AgentCredentials(Protocol):
    """Who an ``Authorization`` header names."""

    def identify(self, authorization: str) -> Optional[str]:
        """The node it names; "" for this host's own agent; None when refused."""
        ...


class RunSecret:
    """This host's agents: the run's secret, compared in constant time."""

    def __init__(self, secret: str) -> None:
        self._secret = secret.encode()

    def identify(self, authorization: str) -> Optional[str]:
        token = _bearer(authorization)
        return "" if token and hmac.compare_digest(token.encode(), self._secret) else None


class NodeTokens:
    """Other machines' agents: a node token (``token issue --node``), whose name is the node."""

    def __init__(self, store: "TokenStore") -> None:
        self._store = store

    def identify(self, authorization: str) -> Optional[str]:
        holder = self._store.verify(_bearer(authorization))
        return holder.name if holder is not None else None


class AgentControl:
    """The three calls of ``omnia.agent.v1.AgentControl`` over one ``AgentDirectory``."""

    #: The largest KV event batch taken (an agent splits its own below it).
    MAX_KV_BODY: ClassVar[int] = (1 << 20) + 65536

    def __init__(self, directory: Optional["AgentDirectory"],
                 credentials: AgentCredentials) -> None:
        """``directory``: the agents it hears (None: no agent, only gateway workers' calls)."""
        self._directory = directory
        self._credentials = credentials
        #: Each path -> what answers it (a table: a new version is new paths).
        self._calls: dict[str, Callable[[bytes, str], Awaitable[dict]]] = {}
        if directory is not None:
            self._calls.update({AgentPaths.REGISTER: self.register,
                                AgentPaths.REPORT: self.report,
                                AgentPaths.POLL_COMMANDS: self.commands})
        self._routes: Optional["RouteTableSource"] = None
        self._ledger: Optional["QuotaLedger"] = None
        self._kv: Optional["KvFeed"] = None

    def serve_routes(self, source: "RouteTableSource") -> None:
        """Serve the route table's ``Watch`` from ``source`` too (the run secret's listener
        only)."""
        self._routes = source
        self._calls[RoutePaths.WATCH] = self.watch

    def serve_quota(self, ledger: "QuotaLedger") -> None:
        """Serve the quota ledger's ``Lease`` too (tenancy; the run secret's listener only)."""
        self._ledger = ledger
        self._calls[QuotaPaths.LEASE] = self.lease

    def serve_kv(self, feed: "KvFeed") -> None:
        """Take the agents' KV events (``omnia.kv.v1``, D25) into ``feed`` too: on both
        listeners, each run scoped to the caller's node (none without a directory)."""
        self._kv = feed
        if self._directory is not None:
            self._calls[KvPaths.PUBLISH] = self.publish_kv

    def knows(self, path: str) -> bool:
        return path in self._calls

    async def call(self, path: str, authorization: str, body: bytes) -> dict:
        """Answer one call.

        Raises:
            AgentDenied: an unknown path (404), a wrong credential (401), a body that is not the
                call's message (400), or a node the directory refuses (403).
        """
        answer = self._calls.get(path)
        if answer is None:
            raise AgentDenied.not_found(path)
        node = self._credentials.identify(authorization)
        if node is None:
            raise AgentDenied.unauthenticated()
        return await answer(body, node)

    async def register(self, body: bytes, node: str = "") -> dict:
        registration = self._read(Registration, body)
        if not registration.agent_id:
            raise AgentDenied(400, "invalid_argument", "agent_id is required")
        try:
            return AGENT_WIRE.encode(self._directory.register(registration, node=node))
        except AgentRefused as exc:
            raise AgentDenied.refused(exc) from None

    async def report(self, body: bytes, node: str = "") -> dict:
        return AGENT_WIRE.encode(self._directory.report(self._read(Report, body), node=node))

    async def commands(self, body: bytes, node: str = "") -> dict:
        return AGENT_WIRE.encode(await self._directory.commands(self._read(CommandPoll, body),
                                                                node=node))

    async def watch(self, body: bytes, node: str = "") -> dict:
        """The route table once it is newer than the reader's, or after its wait.

        Raises:
            AgentDenied: a node's credential (403), or a body that is not a ``WatchRequest``
                (400).
        """
        if node or self._routes is None:
            raise AgentDenied(403, "permission_denied", "only this host may read the route table")
        try:
            request = ROUTING_WIRE.loads(WatchRequest, body)
        except WireError as exc:
            raise AgentDenied(400, "invalid_argument", str(exc)) from None
        snapshot = await self._routes.watch(request.known_epoch, request.known_version,
                                            request.wait_seconds)
        return ROUTING_WIRE.encode(snapshot)

    async def lease(self, body: bytes, node: str = "") -> dict:
        """A gateway's lease of its tenants' allowances, in chunks (a remote lease).

        Raises:
            AgentDenied: a node's credential (403), or a body that is not a ``LeaseRequest``
                (400).
        """
        if node or self._ledger is None:
            raise AgentDenied(403, "permission_denied", "only this host may lease quotas")
        try:
            request = QUOTA_WIRE.loads(LeaseRequest, body)
        except WireError as exc:
            raise AgentDenied(400, "invalid_argument", str(exc)) from None
        return QUOTA_WIRE.encode(self._ledger.lease_now(request, exact=False))

    async def publish_kv(self, body: bytes, node: str = "") -> dict:
        """One agent's batch of KV events, applied for the replicas on its own node; a stale
        epoch answers ``reregister`` and applies nothing.

        Raises:
            AgentDenied: a body over :attr:`MAX_KV_BODY` or not a ``KvEventBatch`` (400).
        """
        if len(body) > self.MAX_KV_BODY:
            raise AgentDenied(400, "invalid_argument",
                              f"a KV event batch is at most {self.MAX_KV_BODY} bytes")
        try:
            batch = KV_WIRE.loads(KvEventBatch, body)
        except WireError as exc:
            raise AgentDenied(400, "invalid_argument", str(exc)) from None
        if self._kv is None or not self._directory.holds(batch.agent_id, batch.epoch, node):
            return KV_WIRE.encode(KvAck(reregister=True))
        return KV_WIRE.encode(await self._kv.publish(batch, node=node))

    @staticmethod
    def _read(message: type, body: bytes) -> Any:
        try:
            return AGENT_WIRE.loads(message, body)
        except WireError as exc:
            raise AgentDenied(400, "invalid_argument", str(exc)) from None
