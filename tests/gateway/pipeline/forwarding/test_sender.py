"""``ReplicaSender``: what an engine sees of a client's request, straight or through a node's proxy;
a stream returned as it begins, any other reply whole; and nothing-reached-the-engine said as
``NotDelivered``."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from omnia_infer.core.contracts.admission.grant import Target
from omnia_infer.core.contracts.agent.protocol import UNSENT_HEADER
from omnia_infer.gateway.pipeline.exchange import UpstreamCall
from omnia_infer.gateway.pipeline.forwarding.sender import NotDelivered, ReplicaSender


def _call(path="/x", body=b"", headers=()):
    return UpstreamCall("text", "POST", path, body, dict(headers))


class Engine:
    def __init__(self, response: httpx.Response | Exception) -> None:
        self.response = response
        self.seen: list[httpx.Request] = []
        self.client = httpx.AsyncClient(transport=httpx.MockTransport(self._answer))

    def _answer(self, request: httpx.Request) -> httpx.Response:
        self.seen.append(request)
        if isinstance(self.response, Exception):
            raise self.response
        return self.response

    @property
    def local(self) -> Target:
        return Target("http://127.0.0.1:9001", self.client)

    @property
    def proxied(self) -> Target:
        return Target("https://node-b.example:8724", self.client, True,
                      {"Authorization": "Bearer data", "X-Omnia-Replica": "m#2/4"})


async def test_an_engine_sees_the_request_without_what_was_the_gateways():
    engine = Engine(httpx.Response(200, json={"ok": True}))
    response = await ReplicaSender.send(engine.local, "m", _call(
        "/v1/chat/completions", b'{"model": "alias"}', {
            "Content-Type": "application/json", "Host": "gw", "Content-Length": "9",
            "Authorization": "Bearer t", "X-Api-Key": "t", "Cookie": "c", "X-Omnia-Mode": "gpu",
            "Connection": "close", "X-Request-Id": "r1"}))
    [request] = engine.seen
    assert str(request.url) == "http://127.0.0.1:9001/v1/chat/completions"
    assert json.loads(request.content) == {"model": "m"}
    assert not {"authorization", "x-api-key", "cookie", "x-omnia-mode"} & set(request.headers)
    assert (request.headers["host"], request.headers["connection"]) == ("127.0.0.1:9001",
                                                                        "keep-alive")
    assert request.headers["content-length"] == str(len(request.content))
    assert request.headers["content-type"] == "application/json"
    assert request.headers["x-request-id"] == "r1" and response.json() == {"ok": True}


@pytest.mark.parametrize("ours, seen", [("gateway-id", ["gateway-id"]), ("", ["client"])])
async def test_the_requests_own_id_goes_in_place_of_the_clients(ours, seen):
    """Where it has one: the engine's logs then name it as the gateway's do."""
    engine = Engine(httpx.Response(200, json={}))
    await ReplicaSender.send(engine.local, "m", _call(headers={
        "x-REQUEST-id": "client", "x-extra": "kept"}), ours)
    [request] = engine.seen
    assert request.headers.get_list("x-request-id") == seen
    assert request.headers["x-extra"] == "kept"


@pytest.mark.parametrize("name", ["authorization", "Authorization", "AUTHORIZATION"])
async def test_a_proxy_gets_the_nodes_token_never_the_callers(name):
    """Whatever the case of the caller's: exactly one Authorization goes out."""
    engine = Engine(httpx.Response(200, json={}))
    await ReplicaSender.send(engine.proxied, "m",
                             _call("/v1/embeddings", b"{}", {name: "Bearer client"}))
    [request] = engine.seen
    assert str(request.url) == "https://node-b.example:8724/v1/embeddings"
    assert request.headers.get_list("authorization") == ["Bearer data"]
    assert request.headers["x-omnia-replica"] == "m#2/4"


def test_a_json_object_gets_the_replicas_model_and_anything_else_goes_as_it_came():
    assert json.loads(ReplicaSender.body(b'{"model": "alias", "n": 1}', "real")) == {
        "model": "real", "n": 1}
    for body in (b"[1, 2]", b"not json {", b"", b'  {"broken": '):
        assert ReplicaSender.body(body, "real") == body
    assert ReplicaSender.body(b'{"model": "x"}', "") == b'{"model": "x"}'


async def _events():
    yield b"data: 1\n\n"


async def test_a_stream_is_returned_as_it_begins():
    engine = Engine(httpx.Response(200, headers={"content-type": "text/event-stream"},
                                   content=_events()))
    response = await ReplicaSender.send(engine.local, "m",
                                        _call("/v1/chat/completions", b"{}"))
    assert ReplicaSender.streams(response)
    assert not response.is_closed  # left open: the relay reads it chunk by chunk
    assert await response.aread() == b"data: 1\n\n"
    await response.aclose()


@pytest.mark.parametrize("error", [httpx.ReadError("reset mid-reply"), asyncio.CancelledError()])
async def test_a_reply_that_cannot_be_read_to_its_end_is_closed(error):
    """Or its connection would stay open, and the engine go on with it."""

    class Breaking(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self):
            yield b'{"half'
            raise error

        async def aclose(self):
            self.closed = True

    reply = Breaking()
    with pytest.raises(type(error)):
        await ReplicaSender.send(Engine(httpx.Response(200, stream=reply)).local, "m", _call())
    assert reply.closed


@pytest.mark.parametrize("error", [httpx.ConnectError, httpx.ConnectTimeout])
@pytest.mark.parametrize("proxied", [False, True])
async def test_a_refused_connection_is_not_delivered(error, proxied):
    engine = Engine(error("refused"))
    with pytest.raises(NotDelivered, match="refused") as caught:
        await ReplicaSender.send(engine.proxied if proxied else engine.local, "m", _call())
    assert caught.value.unreachable is proxied and isinstance(caught.value.__cause__, error)


async def test_a_proxys_unsent_marker_is_not_delivered():
    engine = Engine(httpx.Response(503, headers={UNSENT_HEADER: "1"}, json={}))
    with pytest.raises(NotDelivered, match=r"did not forward the request \(503\)") as caught:
        await ReplicaSender.send(engine.proxied, "m", _call())
    assert not caught.value.unreachable


async def test_an_answer_of_the_engines_own_is_passed_on_whatever_it_says():
    engine = Engine(httpx.Response(503, json={"error": "busy"}))
    response = await ReplicaSender.send(engine.proxied, "m", _call())
    assert response.status_code == 503 and response.json() == {"error": "busy"}


async def test_only_a_proxy_can_say_that_a_request_was_not_forwarded():
    """An engine on this machine has read what it answers: it is never asked again."""
    engine = Engine(httpx.Response(503, headers={UNSENT_HEADER: "1"}, json={"error": "busy"}))
    response = await ReplicaSender.send(engine.local, "m", _call())
    assert response.status_code == 503 and response.json() == {"error": "busy"}
