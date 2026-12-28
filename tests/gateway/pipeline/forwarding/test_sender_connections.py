"""An engine that ends its connection after a streamed reply although it promised to keep it
(``ClosingEngine``, llama-server): no request is lost on such a connection, whoever sends it: the
one process, a gateway worker, or a node's proxy. And one that such an engine did read is never sent
to it again, answered or not."""

from __future__ import annotations

import asyncio
import contextlib

import httpx
import pytest

from omnia_infer.agent.host import ReplicaBook
from omnia_infer.agent.host.proxy import ReplicaProxy
from omnia_infer.coordinator.replicas.replica import Replica
from omnia_infer.core.contracts.agent.messages import LoadOrder
from omnia_infer.core.contracts.agent.protocol import REPLICA_HEADER, UNSENT_HEADER
from omnia_infer.core.contracts.gateway.messages import Admitted
from omnia_infer.gateway.link.admission import EngineConnections
from omnia_infer.gateway.pipeline.exchange import UpstreamCall
from omnia_infer.gateway.pipeline.forwarding.sender import ReplicaSender
from tests.fakes.closing_engine import ClosingEngine
from tests.fakes.runs import serves
from tests.helpers import gpu


def _call(body):
    return UpstreamCall("text", "POST", "/v1/chat/completions", body)


class OneProcess:
    """The gateway and its engines in one process."""

    def __init__(self, engine, keeps_connections=False):
        self.replica = Replica("m", lambda *_: None, keeps_connections=keeps_connections)
        serves(self.replica, engine.port)

    async def send(self, body):
        return await ReplicaSender.send(self.replica.target, "m", _call(body))


class GatewayWorker:
    """A gateway worker: what the supervisor's grant says of the way."""

    def __init__(self, engine, keeps_connections=False):
        there = OneProcess(engine, keeps_connections).replica.target
        self.target = EngineConnections().target(Admitted(
            1, 2, "m#1/1", there.base_url, there.proxied, there.headers))

    async def send(self, body):
        return await ReplicaSender.send(self.target, "m", _call(body))


class Door:
    """A node's proxy, as a run on it is reached."""

    base_url = "http://node"
    headers = {"Authorization": "Bearer data", REPLICA_HEADER: "m#1/1"}

    def __init__(self, client):
        self.client = client


class AnotherMachine:
    """The proxy of the node its engine runs on."""

    def __init__(self, engine, keeps_connections=False):
        book = ReplicaBook(lambda order, launch: FakeRunning(engine.port))
        book.adopt(LoadOrder("m#1", gpu(0), generation=1), None)
        proxy = ReplicaProxy(book, lambda: "data")
        there = OneProcess(engine, keeps_connections)
        there.replica._run.target = Door(
            httpx.AsyncClient(transport=httpx.ASGITransport(proxy)))
        self.send = there.send


class FakeRunning:
    running = True

    def __init__(self, port):
        self.port = port


SENDERS = pytest.mark.parametrize("sender", [OneProcess, GatewayWorker, AnotherMachine])


async def _ask(sender, n, *, stream=True) -> int:
    response = await sender.send(ClosingEngine.request(n, stream=stream))
    async for _chunk in response.aiter_bytes():
        pass
    await response.aclose()
    return response.status_code


@SENDERS
async def test_no_request_is_lost_on_a_connection_the_engine_ends(sender):
    async with ClosingEngine() as engine:
        asking = sender(engine)
        assert [await _ask(asking, n) for n in range(4)] == [200] * 4, "one after the other"
        together = await asyncio.gather(*(_ask(asking, n) for n in range(4, 36)))
        assert together == [200] * 32
        assert [await _ask(asking, n, stream=n % 2 == 0) for n in range(36, 40)] == [200] * 4
    assert sorted(engine.read) == list(range(40)) and engine.lost == 0
    assert engine.connections == 40, "each on a connection of its own"


@SENDERS
async def test_the_fault_it_keeps_away(sender):
    """Such an engine taken at its word loses the next request. That this fails says that the test
    above holds something."""
    async with ClosingEngine() as engine:
        asking = sender(engine, keeps_connections=True)
        assert await _ask(asking, 0) == 200
        with contextlib.suppress(httpx.HTTPError):
            assert await _ask(asking, 1) == 502, "a node's proxy says that its engine failed"
    assert engine.lost == 1 and engine.read == [0]


@SENDERS
async def test_an_engine_that_keeps_its_connections_is_asked_on_one(sender):
    async with ClosingEngine() as engine:
        asking = sender(engine, keeps_connections=True)
        assert [await _ask(asking, n, stream=False) for n in range(5)] == [200] * 5
    assert engine.read == list(range(5)) and engine.connections == 1


@SENDERS
@pytest.mark.parametrize("keeps_connections", [True, False])
async def test_a_request_the_engine_read_is_never_sent_to_it_again(sender, keeps_connections):
    async with ClosingEngine(drops=True) as engine:
        asking = sender(engine, keeps_connections)
        with contextlib.suppress(httpx.RemoteProtocolError, httpx.ReadError):
            response = await asking.send(ClosingEngine.request(0, stream=True))
            assert response.status_code == 502 and UNSENT_HEADER not in response.headers
        await asyncio.sleep(0.02)
    assert engine.read == [0] and engine.connections == 1
