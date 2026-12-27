"""``HttpChatEndpoint`` against a real loopback server: lines arrive one at a time, before the
stream ends; one connection is kept alive per thread; an error status is a reply, not an
exception; the key and the mode header are sent."""

from __future__ import annotations

import asyncio
import time

import pytest

import omnia_infer
from omnia_infer.bootstrap.commands.tools.bench.endpoint import HttpChatEndpoint, HttpProtocolError
from omnia_infer.bootstrap.commands.tools.bench.plan import BenchPlan
from omnia_infer.bootstrap.commands.tools.bench.timing import TimedRequest
from tests.bootstrap.commands.tools.bench.fake_engine import FakeStreamingEngine
from tests.helpers import free_port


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


async def test_identity_encoding_and_a_user_agent_are_sent():
    with FakeStreamingEngine() as engine:
        reply = await HttpChatEndpoint(engine.url).open(_body(), {})
        [line async for line in reply.lines]
        reply.close()
    [headers] = engine.received
    assert headers["accept-encoding"] == "identity"
    assert headers["user-agent"] == f"omnia-infer-bench/{omnia_infer.__version__}"


@pytest.mark.parametrize("headers", [{"X-Request-Id": "a\r\nX-Evil: 1"},
                                     {"X-Request-Id": "a\nb"}, {"X-A\r\nB": "c"}])
async def test_a_cr_or_lf_in_a_header_is_refused_before_sending(headers):
    with FakeStreamingEngine() as engine:
        with pytest.raises(ValueError):
            await HttpChatEndpoint(engine.url).open(_body(), headers)
    assert engine.received == [] and engine.connections == 0


async def test_a_cr_or_lf_in_the_key_is_refused():
    with FakeStreamingEngine() as engine:
        with pytest.raises(ValueError):
            await HttpChatEndpoint(engine.url, "key\r\nX-Evil: 1").open(_body(), {})


def test_the_protocol_error_is_exported_with_the_package():
    import omnia_infer.bootstrap.commands.tools.bench as bench

    assert bench.HttpProtocolError is HttpProtocolError and "HttpProtocolError" in bench.__all__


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


async def _raw_server(reply: bytes):
    """A loopback server that answers every request with ``reply``, byte for byte."""

    async def handle(reader, writer):
        head = await reader.readuntil(b"\r\n\r\n")
        length = next((int(line.split(b":")[1]) for line in head.split(b"\r\n")
                       if line.lower().startswith(b"content-length:")), 0)
        await reader.readexactly(length)
        writer.write(reply)
        await writer.drain()
        await asyncio.sleep(0.5)
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    return server, f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"


@pytest.mark.parametrize("reply", [
    b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\ndata: x\r\n",
    b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n\r\n",
    b"HTTP/1.1 200 OK\r\nContent-Length: 10, 10\r\n\r\n0123456789",
])
async def test_a_malformed_framing_is_a_protocol_error(reply):
    server, url = await _raw_server(reply)
    async with server:
        answered = await HttpChatEndpoint(url).open(_body(), {})
        with pytest.raises(HttpProtocolError):
            [line async for line in answered.lines]
        answered.close()


async def test_a_malformed_reply_fails_one_request_not_the_run():
    server, url = await _raw_server(
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n")
    async with server:
        timing = await TimedRequest(HttpChatEndpoint(url)).run("r", _body())
    assert not timing.ok and timing.error == "connection_error"
