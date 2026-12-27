"""A gateway worker's links to the supervisor's control listener: the route table it watches
(``WatchedRouteTable``) and the quota ledger it leases from (``LeasedQuotaSource``)."""

from __future__ import annotations

import asyncio
import json
import time

import httpx
import pytest

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.inference.serving.gateway.links import LeasedQuotaSource, WatchedRouteTable
from omnia_infer.inference.serving.quota.terms import QUOTA_WIRE, LeaseReply, LeaseRequest
from omnia_infer.inference.serving.routing.table.routes import (
    ROUTING_WIRE,
    ModelRoutes,
    RouteTableSnapshot,
)

ROW = ModelRoutes("m", "gpu", "text", "vllm", 1)


class Control:
    """A control listener answering watches from a list of (status, snapshot) steps, the last
    one again and again; each watch's body is kept."""

    def __init__(self, *steps) -> None:
        self.steps = list(steps)
        self.asked: list[dict] = []
        self.headers: list[str] = []

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        self.asked.append(json.loads(request.content))
        self.headers.append(request.headers.get("authorization", ""))
        step = self.steps.pop(0) if len(self.steps) > 1 else self.steps[0]
        if isinstance(step, Exception):
            raise step
        status, snapshot = step
        await asyncio.sleep(0)
        body = ROUTING_WIRE.dumps(snapshot) if snapshot is not None else b"{}"
        return httpx.Response(status, content=body)


def _table(control: Control) -> WatchedRouteTable:
    return WatchedRouteTable("http://control/", "secret", reader_id="gw-0",
                             transport=httpx.MockTransport(control))


async def _until(done) -> None:
    deadline = time.monotonic() + 10
    while not done():
        assert time.monotonic() < deadline, "timed out waiting"
        await asyncio.sleep(0.01)


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(WatchedRouteTable, "idle_seconds", 0.01)
    monkeypatch.setattr(WatchedRouteTable, "max_backoff_seconds", 0.01)


async def test_it_keeps_the_last_table_and_adopts_a_newer_one_or_another_epoch():
    control = Control((200, RouteTableSnapshot(7, 1, (ROW,))),
                      (200, RouteTableSnapshot(7, 1, (ROW,))),
                      (200, RouteTableSnapshot(7, 3)),
                      (200, RouteTableSnapshot(9, 1, (ROW,))))
    table = _table(control)
    running = asyncio.ensure_future(table.run())
    try:
        assert await table.first(within=10)
        await _until(lambda: table.current().epoch == 9)
    finally:
        running.cancel()
    assert table.routes(ModelRef("m", Mode.GPU)) == ROW
    assert table.routes(ModelRef("m", Mode.CPU)) is None
    asked = [(a.get("known_epoch", 0), a.get("known_version", 0)) for a in control.asked[:4]]
    assert asked == [(0, 0), (7, 1), (7, 1), (7, 3)]
    assert control.asked[0]["reader_id"] == "gw-0" and control.headers[0] == "Bearer secret"


def test_an_older_version_of_the_same_epoch_is_not_adopted():
    table = _table(Control((200, None)))
    assert table.adopt(RouteTableSnapshot(7, 4, (ROW,)))
    assert not table.adopt(RouteTableSnapshot(7, 2))
    assert table.current().version == 4 and table.routes(ModelRef("m", Mode.GPU)) == ROW


async def test_a_failed_watch_backs_off_and_the_last_table_routes_meanwhile():
    control = Control((200, RouteTableSnapshot(7, 1, (ROW,))), httpx.ConnectError("down"),
                      (503, None), (200, RouteTableSnapshot(7, 2, (ROW,))))
    table = _table(control)
    running = asyncio.ensure_future(table.run())
    try:
        await _until(lambda: table.current().version == 2)
    finally:
        running.cancel()
    assert len(control.asked) >= 4


@pytest.mark.parametrize("status", [401, 404])
async def test_a_refusal_ends_the_watch(status):
    with pytest.raises(PermissionError, match=str(status)):
        await _table(Control((status, None))).run()


async def test_no_table_within_the_wait_is_said():
    control = Control(httpx.ConnectError("down"))
    table = _table(control)
    running = asyncio.ensure_future(table.run())
    try:
        assert not await table.first(within=0.05)
    finally:
        running.cancel()


async def test_watch_answers_at_once_for_another_table_else_after_a_change():
    table = _table(Control((200, None)))
    table.adopt(RouteTableSnapshot(7, 1))
    assert (await table.watch(0, 0, 5)).version == 1
    waiting = asyncio.ensure_future(table.watch(7, 1, 5))
    await asyncio.sleep(0)
    table.adopt(RouteTableSnapshot(7, 2))
    assert (await waiting).version == 2
    assert (await table.watch(7, 2, 0)).version == 2


async def test_the_lease_client_posts_the_request_and_reads_the_reply():
    seen = []

    async def ledger(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.path, request.headers["authorization"],
                     QUOTA_WIRE.loads(LeaseRequest, request.content)))
        return httpx.Response(200, content=QUOTA_WIRE.dumps(LeaseReply(5, 10.0)))

    source = LeasedQuotaSource("http://control", "secret", transport=httpx.MockTransport(ledger))
    try:
        reply = await source.lease(LeaseRequest("gw-1", 3))
    finally:
        await source.aclose()
    assert reply == LeaseReply(5, 10.0)
    assert seen == [("/omnia.quota.v1.Quota/Lease", "Bearer secret", LeaseRequest("gw-1", 3))]
    assert not source.refused.is_set()


@pytest.mark.parametrize("status", [401, 404])
async def test_a_refused_lease_says_so(status):
    async def ledger(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status)

    source = LeasedQuotaSource("http://control", "x", transport=httpx.MockTransport(ledger))
    with pytest.raises(PermissionError):
        await source.lease(LeaseRequest("gw-1", 3))
    assert source.refused.is_set()
    await source.aclose()
