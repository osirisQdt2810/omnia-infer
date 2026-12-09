"""``HttpChatEndpoint`` against a real loopback server: lines arrive one at a time, before the
stream ends; one connection is kept alive per thread; an error status is a reply, not an
exception; the key and the mode header are sent."""

from __future__ import annotations

import asyncio
import time

import pytest

from omnia_infer.inference.bench.endpoint import HttpChatEndpoint
from omnia_infer.inference.bench.plan import BenchPlan
from tests.helpers import free_port
from tests.inference.bench.fake_engine import FakeStreamingEngine


def _body(max_tokens=4):
    return BenchPlan("http://x", "m", max_tokens=max_tokens).body()


async def test_each_line_arrives_before_the_stream_ends():
    with FakeStreamingEngine(delay=0.05) as engine:
        reply = await HttpChatEndpoint(engine.url).open(_body(4), {})
        arrivals = []
        async for line in reply.lines:
            if line.startswith(b"data:"):
                arrivals.append(time.perf_counter())
        reply.close()
    assert reply.status == 200
    assert len(arrivals) == 7  # role, 4 tokens, usage, [DONE]
    assert arrivals[4] - arrivals[1] > 0.1  # spread over the stream, not read at its end


async def test_one_connection_is_kept_alive_across_requests():
    with FakeStreamingEngine() as engine:
        endpoint = HttpChatEndpoint(engine.url)
        for _ in range(3):
            reply = await endpoint.open(_body(), {})
            [line async for line in reply.lines]
            reply.close()
    assert engine.connections == 1


async def test_a_reply_given_up_on_is_not_reused():
    with FakeStreamingEngine(tokens=50) as engine:
        endpoint = HttpChatEndpoint(engine.url)
        reply = await endpoint.open(_body(50), {})
        await reply.lines.__anext__()
        reply.close()
        again = await endpoint.open(_body(), {})
        [line async for line in again.lines]
        again.close()
    assert engine.connections == 2


async def test_an_error_status_is_a_reply_with_its_body():
    with FakeStreamingEngine(status=503) as engine:
        reply = await HttpChatEndpoint(engine.url).open(_body(), {})
        said = b"".join([line async for line in reply.lines])
        reply.close()
    assert reply.status == 503 and b"queue_full" in said


async def test_the_key_the_mode_and_the_callers_headers_are_sent():
    with FakeStreamingEngine() as engine:
        reply = await HttpChatEndpoint(engine.url, "secret-key", mode="gpu").open(
            _body(), {"X-Request-Id": "bench-1"})
        [line async for line in reply.lines]
        reply.close()
    [headers] = engine.received
    assert headers["authorization"] == "Bearer secret-key"
    assert headers["x-omnia-mode"] == "gpu" and headers["x-request-id"] == "bench-1"


async def test_nothing_listening_is_an_os_error():
    with pytest.raises(OSError):
        await HttpChatEndpoint(f"http://127.0.0.1:{free_port()}").open(_body(), {})


async def test_a_kept_alive_socket_the_server_closed_is_reopened_once():
    with FakeStreamingEngine(drop_idle=True) as engine:
        endpoint = HttpChatEndpoint(engine.url)
        for _ in range(2):
            reply = await endpoint.open(_body(), {})
            [line async for line in reply.lines]
            reply.close()
            await asyncio.sleep(0.05)  # the server has closed it by now
        assert reply.status == 200
    assert engine.connections == 2
