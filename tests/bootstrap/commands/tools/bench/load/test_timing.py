"""``TimedRequest`` under a fake clock: exact TTFT, TPOT and gaps; usage or counted events;
reasoning text is a token; an error mid-stream, an error status or no server is a failed
timing with its code."""

from __future__ import annotations

import json

import pytest

from omnia_infer.bootstrap.commands.tools.bench.load.endpoint import ChatReply
from omnia_infer.bootstrap.commands.tools.bench.load.timing import TimedRequest


class StepClock:
    """Each reading one second after the last."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        self.now += 1.0
        return self.now


def _event(payload) -> bytes:
    return b"data: " + json.dumps(payload).encode() + b"\n"


def _token(text="x", key="content"):
    return _event({"choices": [{"delta": {key: text}}]})


ROLE = _event({"choices": [{"delta": {"role": "assistant", "content": ""}}]})
DONE = b"data: [DONE]\n"


class FakeEndpoint:
    def __init__(self, lines=(), status=200, headers=None, error=None):
        self.lines, self.status, self.error = list(lines), status, error
        self.headers = headers or {"x-request-id": "echoed"}
        self.sent = None
        self.closed = False

    async def open(self, body, headers):
        if self.error is not None:
            raise self.error
        self.sent = headers

        def close():
            self.closed = True

        async def lines():
            for line in self.lines:
                yield line

        return ChatReply(self.status, self.headers, lines(), close)


async def test_ttft_tpot_and_the_gaps_are_exact():
    usage = _event({"choices": [], "usage": {"completion_tokens": 4}})
    endpoint = FakeEndpoint([ROLE, b"\n", _token(), _token(), _token(), _token(), usage, DONE])
    timing = await TimedRequest(endpoint, StepClock()).run("bench-1", b"{}")
    # clock: 1 sent; 2, 3, 4, 5 the four tokens; 6 the end
    assert timing.ok and timing.error == "" and timing.status == 200
    assert timing.ttft == 1.0 and timing.gaps == (1.0, 1.0, 1.0)
    assert timing.tpot == pytest.approx((6 - 2) / 3) and timing.e2e == 5.0
    assert timing.output_tokens == 4
    assert timing.server_request_id == "echoed" and endpoint.sent == {"X-Request-Id": "bench-1"}
    assert endpoint.closed


async def test_usage_wins_over_the_events_counted():
    usage = _event({"choices": [], "usage": {"completion_tokens": 9}})
    timing = await TimedRequest(FakeEndpoint([_token(), _token(), usage, DONE]), StepClock()).run(
        "r", b"{}")
    assert timing.output_tokens == 9


async def test_without_usage_the_events_with_text_are_counted():
    timing = await TimedRequest(FakeEndpoint([ROLE, _token(), _token(), _token(), DONE]),
                          StepClock()).run("r", b"{}")
    assert timing.ok and timing.output_tokens == 3


async def test_reasoning_text_is_the_first_token():
    lines = [ROLE, _token("thinking", key="reasoning_content"), _token("answer"), DONE]
    timing = await TimedRequest(FakeEndpoint(lines), StepClock()).run("r", b"{}")
    assert timing.ttft == 1.0 and timing.output_tokens == 2


async def test_an_error_mid_stream_fails_it_with_its_code():
    lines = [ROLE, _token(), _event({"error": {"message": "x", "code": "engine_error"}}), DONE]
    timing = await TimedRequest(FakeEndpoint(lines), StepClock()).run("r", b"{}")
    assert not timing.ok and timing.error == "engine_error"


async def test_a_stream_cut_short_is_incomplete():
    timing = await TimedRequest(FakeEndpoint([ROLE, _token()]), StepClock()).run("r", b"{}")
    assert not timing.ok and timing.error == "incomplete_stream"


async def test_a_503_is_failed_with_the_bodys_code():
    body = json.dumps({"error": {"code": "queue_full", "type": "queue_full"}}).encode()
    endpoint = FakeEndpoint([body], status=503)
    timing = await TimedRequest(endpoint, StepClock()).run("r", b"{}")
    assert (timing.ok, timing.status, timing.error) == (False, 503, "queue_full")
    assert endpoint.closed


async def test_an_error_body_that_is_not_json_is_its_status():
    timing = await TimedRequest(FakeEndpoint([b"Bad Gateway"], status=502), StepClock()).run(
        "r", b"{}")
    assert timing.error == "http_502"


@pytest.mark.parametrize("error, code", [(ConnectionRefusedError(), "connection_refused"),
                                         (TimeoutError(), "timeout"),
                                         (ConnectionResetError(), "connection_error")])
async def test_no_reply_is_failed_with_its_code(error, code):
    timing = await TimedRequest(FakeEndpoint(error=error), StepClock()).run("r", b"{}")
    assert (timing.ok, timing.status, timing.error) == (False, 0, code)


async def test_its_json_is_in_milliseconds():
    usage = _event({"choices": [], "usage": {"completion_tokens": 2}})
    timing = await TimedRequest(FakeEndpoint([_token(), _token(), usage, DONE]), StepClock()).run(
        "bench-1", b"{}")
    line = timing.to_json()
    assert line["ttft_ms"] == 1000.0 and line["e2e_ms"] == 3000.0 and line["tpot_ms"] == 2000.0
    assert line["request_id"] == "bench-1" and line["output_tokens"] == 2


async def test_a_streamed_request_leaves_its_connection_for_the_next():
    """After ``[DONE]`` the rest of the reply is read (outside the measurement), so every
    request of a client rides one kept-alive connection: no handshake lands in a TTFT."""
    from omnia_infer.bootstrap.commands.tools.bench.load.endpoint import HttpChatEndpoint
    from omnia_infer.bootstrap.commands.tools.bench.plan import BenchPlan
    from tests.bootstrap.commands.tools.bench.load.fake_engine import FakeStreamingEngine

    body = BenchPlan("http://x", "m", max_tokens=4).body()
    with FakeStreamingEngine() as engine:
        timed = TimedRequest(HttpChatEndpoint(engine.url))
        timings = [await timed.run(f"r{n}", body) for n in range(3)]
    assert all(t.ok and t.output_tokens == 4 for t in timings)
    assert engine.connections == 1


async def test_an_error_body_cut_short_is_failed_with_its_status():
    class Cut(FakeEndpoint):
        async def open(self, body, headers):
            reply = await super().open(body, headers)

            async def lines():
                yield b'{"error": '
                raise ConnectionResetError()

            reply.lines = lines()
            return reply

    endpoint = Cut([], status=503)
    timing = await TimedRequest(endpoint, StepClock()).run("r", b"{}")
    assert (timing.ok, timing.status, timing.error) == (False, 503, "http_503")
    assert endpoint.closed


def test_a_usage_s_prompt_and_cached_tokens_are_read_when_said():
    from omnia_infer.bootstrap.commands.tools.bench.load.timing import TimedRequest

    read = TimedRequest._prompt_figures
    assert read({"prompt_tokens": 40, "prompt_tokens_details": {"cached_tokens": 32}}) \
        == (40, 32)
    assert read({"prompt_tokens": 40}) == (40, None)
    assert read({"prompt_tokens": True, "prompt_tokens_details": {"cached_tokens": -1}}) \
        == (None, None)
