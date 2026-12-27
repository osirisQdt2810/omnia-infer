"""``ReplicaSender``: what a gateway worker sends to an engine (or a node's proxy) is what one
process sends: the same headers dropped, the model rewritten, a stream passed on as it comes,
and nothing-reached-the-engine said as ``NotDelivered``."""

from __future__ import annotations

import json

import httpx
import pytest

from omnia_infer.core.contracts.agent.protocol import UNSENT_HEADER
from omnia_infer.core.contracts.gateway.messages import Admitted
from omnia_infer.gateway.pipeline.forwarding.sender import NotDelivered, ReplicaSender

LOCAL = Admitted(1, 2, "m#1/1", "http://127.0.0.1:9001")
PROXIED = Admitted(1, 3, "m#2/4", "https://node-b.example:8724", True,
                   {"Authorization": "Bearer data", "X-Omnia-Replica": "m#2/4"})


class Engine:
    def __init__(self, response: httpx.Response | Exception) -> None:
        self.response = response
        self.seen: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.seen.append(request)
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def test_the_unsent_header_is_the_agent_protocols():
    assert ReplicaSender.UNSENT_HEADER == UNSENT_HEADER


async def test_a_local_send_drops_what_an_engine_never_sees_and_rewrites_the_model():
    engine = Engine(httpx.Response(200, json={"ok": True}))
    sender = ReplicaSender(transport=httpx.MockTransport(engine))
    response = await sender.send(LOCAL, "m", "POST", "/v1/chat/completions",
                                 b'{"model": "alias"}', {"Authorization": "Bearer t",
                                                         "X-Omnia-Mode": "gpu",
                                                         "X-Request-Id": "r1"})
    await sender.aclose()
    [request] = engine.seen
    assert str(request.url) == "http://127.0.0.1:9001/v1/chat/completions"
    assert json.loads(request.content) == {"model": "m"}
    assert "authorization" not in request.headers and "x-omnia-mode" not in request.headers
    assert request.headers["x-request-id"] == "r1"
    assert response.json() == {"ok": True}


async def test_a_proxied_send_carries_the_grants_headers():
    engine = Engine(httpx.Response(200, json={}))
    sender = ReplicaSender(transport=httpx.MockTransport(engine))
    await sender.send(PROXIED, "m", "POST", "/v1/embeddings", b"{}",
                      {"Authorization": "Bearer client"})
    await sender.aclose()
    [request] = engine.seen
    assert str(request.url) == "https://node-b.example:8724/v1/embeddings"
    assert request.headers.get_list("authorization") == ["Bearer data"]
    assert request.headers["x-omnia-replica"] == "m#2/4"


async def _events():
    yield b"data: 1\n\n"


async def test_a_stream_is_returned_as_it_begins():
    engine = Engine(httpx.Response(200, headers={"content-type": "text/event-stream"},
                                   content=_events()))
    sender = ReplicaSender(transport=httpx.MockTransport(engine))
    response = await sender.send(LOCAL, "m", "POST", "/v1/chat/completions", b"{}", {})
    assert not response.is_closed  # left open: the relay reads it chunk by chunk
    assert await response.aread() == b"data: 1\n\n"
    await response.aclose()
    await sender.aclose()


@pytest.mark.parametrize("grant, unreachable", [(LOCAL, False), (PROXIED, True)])
async def test_a_refused_connection_is_not_delivered(grant, unreachable):
    sender = ReplicaSender(transport=httpx.MockTransport(Engine(httpx.ConnectError("refused"))))
    with pytest.raises(NotDelivered, match=r"m#\d refused it") as caught:
        await sender.send(grant, "m", "POST", "/x", b"", {})
    assert caught.value.unreachable is unreachable
    assert isinstance(caught.value.__cause__, httpx.ConnectError)
    await sender.aclose()


async def test_a_proxys_unsent_marker_is_not_delivered():
    engine = Engine(httpx.Response(503, headers={UNSENT_HEADER: "1"}, json={}))
    sender = ReplicaSender(transport=httpx.MockTransport(engine))
    with pytest.raises(NotDelivered, match="its node did not forward the request") as caught:
        await sender.send(PROXIED, "m", "POST", "/x", b"", {})
    assert not caught.value.unreachable
    await sender.aclose()


async def test_post_reads_an_engines_answer_whole():
    engine = Engine(httpx.Response(200, json={"tokens": [1, 2]}))
    sender = ReplicaSender(transport=httpx.MockTransport(engine))
    response = await sender.post("http://127.0.0.1:9", "/tokenize", b"{}",
                                 {"Content-Type": "application/json"})
    await sender.aclose()
    assert response.json() == {"tokens": [1, 2]}
