"""``ReplicaProxy``: a bad or missing data token is 401; a run that is not the current one, not
running, or whose engine refuses the connection is 503 with the unsent marker; a stream comes
through chunk by chunk from a real (fake) engine; a caller that goes away closes the engine's
stream; and the proxy's own headers and the hop-by-hop ones never reach the engine."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from omnia_infer.agent.host import ReplicaBook, ReplicaProxy
from omnia_infer.core.contracts.agent.messages import LoadOrder
from omnia_infer.core.contracts.agent.protocol import REPLICA_HEADER, UNSENT_HEADER
from omnia_infer.core.contracts.engine.launch import WorkerLaunch
from tests.fakes.engine_server import FakeEngineServer
from tests.helpers import free_port, gpu, until

TOKEN = "d4ta-t0ken"
CHAT = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}


class Process:
    def __init__(self, port, running=True):
        self.replica_id, self.port, self.running = "m#1", port, running


def _proxy(port, *, generation=2, running=True, token=TOKEN):
    book = ReplicaBook(lambda order, launch: Process(port, running))
    book.adopt(LoadOrder("m#1", gpu(0), generation=generation), WorkerLaunch(("x",)))
    return ReplicaProxy(book, lambda: token)


def _headers(run="m#1/2", token=TOKEN):
    headers = {REPLICA_HEADER: run}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


async def _post(proxy, headers, body=CHAT):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy),
                                 base_url="http://node") as client:
        return await client.post("/v1/chat/completions", json=body, headers=headers)


@pytest.mark.parametrize("token", ["", "wrong"])
async def test_a_bad_or_missing_token_is_401(token):
    proxy = _proxy(free_port())
    response = await _post(proxy, _headers(token=token))
    await proxy.aclose()
    assert response.status_code == 401 and UNSENT_HEADER not in response.headers


async def test_a_second_authorization_is_refused_whichever_comes_first():
    proxy = _proxy(free_port())
    caller = Caller(b"{}")
    for headers in ([("authorization", f"Bearer {TOKEN}"), ("authorization", "Bearer other")],
                    [("authorization", "Bearer other"), ("authorization", f"Bearer {TOKEN}")]):
        scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions",
                 "query_string": b"", "headers": [(k.encode(), v.encode()) for k, v in
                                                  [*headers, (REPLICA_HEADER.lower(), "m#1/2")]]}
        caller.sent.clear()
        await proxy(scope, caller.receive, caller.send)
        assert caller.sent[0]["status"] == 401
    await proxy.aclose()


async def test_before_its_first_lease_everything_is_refused():
    proxy = _proxy(free_port(), token="")
    response = await _post(proxy, _headers(token="anything"))
    await proxy.aclose()
    assert response.status_code == 401


@pytest.mark.parametrize("run, running", [("m#1/1", True), ("m#1/3", True), ("x#9/2", True),
                                          ("m#1", True), ("", True), ("m#1/2", False)])
async def test_a_run_that_is_not_current_and_running_is_unsent(run, running):
    proxy = _proxy(free_port(), running=running)
    response = await _post(proxy, _headers(run=run))
    await proxy.aclose()
    assert response.status_code == 503 and response.headers[UNSENT_HEADER] == "1"


async def test_an_engine_that_refuses_the_connection_is_unsent():
    proxy = _proxy(free_port())
    response = await _post(proxy, _headers())
    await proxy.aclose()
    assert response.status_code == 503 and response.headers[UNSENT_HEADER] == "1"


async def test_an_answer_comes_back_as_the_engine_gave_it():
    with FakeEngineServer(model="m", tokens=3) as engine:
        proxy = _proxy(engine.port)
        response = await _post(proxy, _headers())
        await proxy.aclose()
    assert response.status_code == 200 and UNSENT_HEADER not in response.headers
    assert response.json()["choices"][0]["message"]["content"] == "tok0 tok1 tok2 "


class Caller:
    """One ASGI request, by hand: its body, then a disconnect when :meth:`leave` is called."""

    def __init__(self, body: bytes):
        self.body = body
        self.sent: list[dict] = []
        self._left = asyncio.Event()
        self._body_sent = False

    def leave(self):
        self._left.set()

    async def receive(self):
        if not self._body_sent:
            self._body_sent = True
            return {"type": "http.request", "body": self.body, "more_body": False}
        await self._left.wait()
        return {"type": "http.disconnect"}

    async def send(self, message):
        self.sent.append(message)

    def chunks(self):
        return [m["body"] for m in self.sent if m["type"] == "http.response.body" and m["body"]]

    @staticmethod
    def scope(headers):
        return {"type": "http", "method": "POST", "path": "/v1/chat/completions",
                "query_string": b"", "headers": [(k.lower().encode(), v.encode())
                                                 for k, v in headers.items()]}


async def test_a_stream_comes_through_chunk_by_chunk():
    with FakeEngineServer(model="m", tokens=4, delay=0.02) as engine:
        proxy = _proxy(engine.port)
        caller = Caller(json.dumps({**CHAT, "stream": True}).encode())
        await proxy(Caller.scope(_headers()), caller.receive, caller.send)
        await proxy.aclose()
    start = caller.sent[0]
    assert start["status"] == 200
    assert (b"content-type", b"text/event-stream") in start["headers"]
    chunks = caller.chunks()
    assert len(chunks) >= 5 and b"".join(chunks).endswith(b"data: [DONE]\n\n")
    assert caller.sent[-1] == {"type": "http.response.body", "body": b"", "more_body": False}


async def test_a_caller_that_leaves_ends_the_engines_stream():
    with FakeEngineServer(model="m", tokens=200, delay=0.02) as engine:
        proxy = _proxy(engine.port)
        caller = Caller(json.dumps({**CHAT, "stream": True}).encode())
        relay = asyncio.ensure_future(proxy(Caller.scope(_headers()), caller.receive,
                                            caller.send))
        await until(lambda: len(caller.chunks()) >= 2)
        caller.leave()
        await asyncio.wait_for(relay, 1.0)
        await until(lambda: engine.cancelled == 1, timeout=1.0)
        await proxy.aclose()
    assert len(caller.chunks()) < 200


async def test_its_own_and_hop_by_hop_headers_never_reach_the_engine():
    headers = {**_headers(), "Keep-Alive": "5", "Proxy-Authorization": "x", "TE": "trailers",
               "X-Request-Id": "r-1"}
    with FakeEngineServer(model="m") as engine:
        proxy = _proxy(engine.port)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy),
                                     base_url="http://node") as client:
            response = await client.post("/echo?x=1", json=CHAT, headers=headers)
        await proxy.aclose()
    seen = response.json()
    assert seen["path"] == "/echo?x=1" and seen["headers"]["x-request-id"] == "r-1"
    assert not {"authorization", REPLICA_HEADER.lower(), "keep-alive", "proxy-authorization",
                "te"} & set(seen["headers"])


async def test_the_lifespan_is_answered():
    sent = []
    messages = iter([{"type": "lifespan.startup"}, {"type": "lifespan.shutdown"}])

    async def receive():
        return next(messages)

    async def send(message):
        sent.append(message["type"])

    proxy = _proxy(4100)
    await proxy({"type": "lifespan"}, receive, send)
    await proxy.aclose()
    assert sent == ["lifespan.startup.complete", "lifespan.shutdown.complete"]


async def test_a_caller_that_leaves_before_the_answer_begins_closes_the_engines_request():
    """An engine still working on its answer (no headers yet): the caller leaves, and the
    engine's connection is closed then, not when it would have answered."""
    received, closed = asyncio.Event(), asyncio.Event()

    async def engine(reader, writer):
        await reader.readuntil(b"\r\n\r\n")
        received.set()
        await reader.read()  # until the proxy closes its side
        closed.set()
        writer.close()

    server = await asyncio.start_server(engine, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    proxy = _proxy(port)
    caller = Caller(json.dumps(CHAT).encode())
    relay = asyncio.ensure_future(proxy(Caller.scope(_headers()), caller.receive, caller.send))
    await asyncio.wait_for(received.wait(), 5)
    caller.leave()
    await asyncio.wait_for(relay, 2.0)
    await asyncio.wait_for(closed.wait(), 2.0)
    assert caller.sent == []
    await proxy.aclose()
    server.close()
    await server.wait_closed()


async def test_a_run_that_ends_while_its_body_comes_in_is_never_forwarded():
    proxy = _proxy(free_port())
    process = proxy._book.process("m#1")

    async def receive():
        process.running = False  # unloaded meanwhile: its port may be someone else's now
        return {"type": "http.request", "body": b"{}", "more_body": False}

    sent = []

    async def send(message):
        sent.append(message)

    await proxy(Caller.scope(_headers()), receive, send)
    await proxy.aclose()
    assert sent[0]["status"] == 503
    assert (UNSENT_HEADER.lower().encode(), b"1") in sent[0]["headers"]
