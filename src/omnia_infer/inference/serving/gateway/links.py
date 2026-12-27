"""A gateway worker's two links to the supervisor's control listener, each over the run's secret:
the route table, long-polled (``omnia.routing.v1``'s ``Watch``, D20), and the quota leases
(``omnia.quota.v1``'s ``Lease``, D24). Both are low-rate and unary, so they stay on HTTP (D30).

Holds: ``WatchedRouteTable`` (the table a worker routes on, kept as last read) and
``LeasedQuotaSource`` (the ledger, as a worker's ``QuotaGate`` leases from it).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import TYPE_CHECKING, ClassVar, Optional, Union

import httpx

from omnia_infer.core.wire import WireError
from omnia_infer.inference.serving.quota.source import QuotaSource
from omnia_infer.inference.serving.quota.terms import (
    QUOTA_WIRE,
    LeaseReply,
    LeaseRequest,
    QuotaPaths,
)
from omnia_infer.inference.serving.routing.table.routes import (
    ROUTING_WIRE,
    ModelRoutes,
    RoutePaths,
    RouteTableSnapshot,
    WatchRequest,
)
from omnia_infer.inference.serving.routing.table.source import RouteTableSource

if TYPE_CHECKING:
    import ssl

    from omnia_infer.client.schemas.values import ModelRef

_LOG = logging.getLogger(__name__)


class WatchedRouteTable(RouteTableSource):
    """The supervisor's route table as a worker holds it: the last table read, replaced by one
    of another epoch or a higher version, read again as soon as it changes (a long-poll). A
    connection it cannot make is tried again with a backoff, routing on the last table
    meanwhile."""

    #: How long one watch may wait for a change.
    wait_seconds: ClassVar[float] = 25.0
    #: The longest backoff after a failed watch.
    max_backoff_seconds: ClassVar[float] = 1.0
    #: The pause after an answer with nothing new that came early (the supervisor is stopping:
    #: it answers every watch at once).
    idle_seconds: ClassVar[float] = 0.5

    def __init__(self, control_url: str, secret: str, *, reader_id: str,
                 transport: Optional[httpx.AsyncBaseTransport] = None) -> None:
        """``transport``: what carries the calls (a test's; the network's when None)."""
        self._url = control_url.rstrip("/") + RoutePaths.WATCH
        self._headers = {"Authorization": f"Bearer {secret}"}
        self._reader_id = reader_id
        self._transport = transport
        self._table = RouteTableSnapshot()
        self._rows: dict[tuple[str, str], ModelRoutes] = {}
        self._changed = asyncio.Event()
        self._first = asyncio.Event()

    # --- RouteTableSource ----------------------------------------------------------------------
    def routes(self, ref: "ModelRef") -> Optional[ModelRoutes]:
        return self._rows.get((ref.id, ref.mode.value))

    def current(self) -> RouteTableSnapshot:
        return self._table

    async def watch(self, known_epoch: int, known_version: int,
                    wait_seconds: float) -> RouteTableSnapshot:
        if (self._table.epoch, self._table.version) != (known_epoch, known_version):
            return self._table
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self._changed.wait(), max(0.0, wait_seconds))
        return self._table

    # --- reading -------------------------------------------------------------------------------
    def adopt(self, snapshot: RouteTableSnapshot) -> bool:
        """Hold ``snapshot`` if it is of another epoch, or newer; whether it was taken."""
        held = self._table
        if snapshot.epoch == held.epoch and snapshot.version <= held.version:
            return False
        self._table = snapshot
        self._rows = {(row.model, row.mode): row for row in snapshot.models}
        self._first.set()
        self._changed.set()
        self._changed = asyncio.Event()
        return True

    async def first(self, within: float) -> bool:
        """Whether a table has been read within ``within`` seconds."""
        try:
            await asyncio.wait_for(self._first.wait(), within)
        except asyncio.TimeoutError:
            return False
        return True

    async def run(self) -> None:
        """Watch until cancelled.

        Raises:
            PermissionError: the supervisor refuses this reader (401 or 404).
        """
        loop = asyncio.get_running_loop()
        backoff = 0.05
        async with httpx.AsyncClient(timeout=self.wait_seconds + 10.0, trust_env=False,
                                     transport=self._transport) as client:
            while True:
                request = WatchRequest(self._table.epoch, self._table.version,
                                       self.wait_seconds, self._reader_id)
                began = loop.time()
                try:
                    response = await client.post(self._url, headers=self._headers,
                                                 content=ROUTING_WIRE.dumps(request))
                    if response.status_code in (401, 404):
                        raise PermissionError(f"the supervisor refuses this route-table reader "
                                              f"({response.status_code})")
                    response.raise_for_status()
                    snapshot = ROUTING_WIRE.loads(RouteTableSnapshot, response.content)
                except (httpx.HTTPError, WireError) as exc:
                    _LOG.debug("route table watch failed (%s); trying again in %.2fs", exc,
                               backoff)
                    await asyncio.sleep(backoff)
                    backoff = min(backoff * 2, self.max_backoff_seconds)
                    continue
                backoff = 0.05
                if not self.adopt(snapshot) and loop.time() - began < self.wait_seconds / 2:
                    await asyncio.sleep(self.idle_seconds)


class LeasedQuotaSource(QuotaSource):
    """The supervisor's quota ledger over HTTP: ``POST <control>/omnia.quota.v1.Quota/Lease``
    with the run's secret. :attr:`refused` is set by a 401 or a 404: this worker may not
    lease."""

    timeout_seconds: ClassVar[float] = 5.0

    def __init__(self, control_url: str, secret: str, *,
                 verify: Union["ssl.SSLContext", bool] = True,
                 transport: Optional[httpx.AsyncBaseTransport] = None) -> None:
        self._url = control_url.rstrip("/") + QuotaPaths.LEASE
        self._client = httpx.AsyncClient(timeout=self.timeout_seconds, verify=verify,
                                         trust_env=False, transport=transport,
                                         headers={"Authorization": f"Bearer {secret}"})
        self.refused = asyncio.Event()

    async def lease(self, request: LeaseRequest) -> LeaseReply:
        """The ledger's answer.

        Raises:
            PermissionError: a 401 or a 404 (:attr:`refused` is set).
            httpx.HTTPError: it could not be reached, or failed.
            ~omnia_infer.core.wire.WireError: its answer is not a ``LeaseReply``.
        """
        response = await self._client.post(self._url, content=QUOTA_WIRE.dumps(request))
        if response.status_code in (401, 404):
            self.refused.set()
            raise PermissionError(f"the supervisor refuses this worker's leases "
                                  f"({response.status_code})")
        response.raise_for_status()
        return QUOTA_WIRE.loads(LeaseReply, response.content)

    async def aclose(self) -> None:
        await self._client.aclose()
