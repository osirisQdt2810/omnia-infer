"""``CoordinatorLink``: an agent process's one connection to its coordinator: the three calls of
the agent protocol, and the KV events' ``Publish`` (``omnia.kv.v1``), as proto3 JSON over
HTTP/1.1 with the run's secret (or a node's token) as a bearer token.

Holds: ``LinkDown``, ``LinkRefused``, ``CoordinatorLink``.

It never uses a proxy (``trust_env`` off): the coordinator is on loopback in phase 2, and an
``HTTP_PROXY`` meant for the internet must not capture it. A node agent reaches its coordinator
over TLS, its certificate checked against the operator's CA (``verify``).
"""

from __future__ import annotations

import ssl
from typing import ClassVar, Optional, Union

import httpx

from omnia_infer.core.contracts.agent.protocol import (
    AGENT_WIRE,
    AgentPaths,
    Beat,
    CommandBatch,
    CommandPoll,
    Lease,
    Registration,
    Report,
)
from omnia_infer.core.contracts.kv.events import KV_WIRE, KvAck, KvEventBatch, KvPaths
from omnia_infer.core.contracts.wire import ProtoJson, WireError


class LinkDown(ConnectionError):
    """The coordinator could not be reached, or did not answer as it should: try again."""


class LinkRefused(PermissionError):
    """The coordinator refused this agent: a wrong secret (401), or a protocol version it does
    not serve (404). Trying again cannot help."""


class CoordinatorLink:
    """``register``, ``report`` and ``commands`` against one coordinator URL."""

    #: The statuses no retry can change.
    REFUSED: ClassVar[frozenset[int]] = frozenset({401, 403, 404})

    def __init__(self, url: str, secret: str, *, timeout: float = 10.0,
                 transport: Optional[httpx.AsyncBaseTransport] = None,
                 verify: Union[ssl.SSLContext, bool] = True) -> None:
        """``verify``: what the coordinator's certificate is checked against (an ``https`` URL);
        True for the system's store."""
        self._timeout = timeout
        self._client = httpx.AsyncClient(
            base_url=url, trust_env=False, timeout=timeout, transport=transport, verify=verify,
            headers={"Content-Type": "application/json"})
        self.authorise(secret)

    def authorise(self, secret: str) -> None:
        """Send ``secret`` as the bearer from now on (a node's token, read again)."""
        self._client.headers["Authorization"] = f"Bearer {secret}"

    async def register(self, registration: Registration, *,
                       timeout: Optional[float] = None) -> Lease:
        return await self._call(AgentPaths.REGISTER, registration, Lease, timeout=timeout)

    async def report(self, report: Report, *, timeout: Optional[float] = None) -> Beat:
        return await self._call(AgentPaths.REPORT, report, Beat, timeout=timeout)

    async def commands(self, poll: CommandPoll, wait: float, *,
                       timeout: Optional[float] = None) -> CommandBatch:
        """Long-poll: the coordinator holds the call up to ``wait`` seconds, so it may take that
        much longer than ``timeout``."""
        return await self._call(AgentPaths.POLL_COMMANDS, poll, CommandBatch,
                                timeout=wait + (timeout or self._timeout))

    async def publish_kv(self, batch: KvEventBatch, *,
                         timeout: Optional[float] = None) -> KvAck:
        """Relay one batch of KV events (``omnia.kv.v1``, D25)."""
        return await self._call(KvPaths.PUBLISH, batch, KvAck, timeout=timeout, wire=KV_WIRE)

    async def _call(self, path: str, message, reply: type, *,
                    timeout: Optional[float] = None, wire: ProtoJson = AGENT_WIRE):
        """Post ``message`` to ``path``; the reply read as ``reply``. ``timeout``: for this call
        (the link's own when None).

        Raises:
            LinkRefused: 401, 403 or 404.
            LinkDown: no answer, another status, or an answer that is not a ``reply``.
        """
        try:
            response = await self._client.post(path, content=wire.dumps(message),
                                               timeout=timeout or self._timeout)
        except httpx.HTTPError as exc:
            raise LinkDown(f"{path}: {type(exc).__name__}: {exc}") from exc
        if response.status_code in self.REFUSED:
            raise LinkRefused(f"{path}: {response.status_code} {response.text[:200]}")
        if response.status_code != 200:
            raise LinkDown(f"{path}: {response.status_code} {response.text[:200]}")
        try:
            return wire.loads(reply, response.content)
        except WireError as exc:
            raise LinkDown(f"{path}: an unreadable reply: {exc}") from exc

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> CoordinatorLink:
        return self

    async def __aexit__(self, *_exc) -> None:
        await self.aclose()
