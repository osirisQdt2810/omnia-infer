"""``BenchRunner``: exactly the count asked for, with that many in flight; for a duration under
a fake clock; the warmup is not measured; one client under a fake clock is reproducible to the
byte, and prints exactly what the threaded runner of 0.13.0 printed; Ctrl+C stops it with what
was measured."""

from __future__ import annotations

import asyncio
import io
import json
import re
import threading
from pathlib import Path

from omnia_infer.bootstrap.commands.tools.bench.load.endpoint import ChatReply
from omnia_infer.bootstrap.commands.tools.bench.load.runner import BenchRunner
from omnia_infer.bootstrap.commands.tools.bench.plan import BenchPlan, Slo
from omnia_infer.bootstrap.commands.tools.bench.results.report import BenchReport
from omnia_infer.bootstrap.commands.tools.bench.results.summary import BenchSummary

URL = "http://127.0.0.1:8721"


class TickClock:
    """Each reading 10 ms after the last, whichever thread reads it."""

    def __init__(self):
        self.now = 0.0
        self._lock = threading.Lock()

    def __call__(self):
        with self._lock:
            self.now += 0.01
            return self.now


class CountingEndpoint:
    """Answers three tokens and a usage event, counting what is in flight at once."""

    def __init__(self, hold: float = 0.0):
        self.ids: list[str] = []
        self.in_flight = 0
        self.most_at_once = 0
        self._hold = hold
        self._lock = threading.Lock()

    async def open(self, body, headers):
        with self._lock:
            self.ids.append(headers["X-Request-Id"])
            self.in_flight += 1
            self.most_at_once = max(self.most_at_once, self.in_flight)

        async def lines():
            if self._hold:
                await asyncio.sleep(self._hold)
            for n in range(3):
                yield (b'data: {"choices": [{"delta": {"content": "t%d"}}]}\n' % n)
            yield b'data: {"choices": [], "usage": {"completion_tokens": 3}}\n'
            yield b"data: [DONE]\n"

        def close():
            with self._lock:
                self.in_flight -= 1

        return ChatReply(200, {}, lines(), close)


def test_the_count_asked_for_with_that_many_at_once():
    endpoint = CountingEndpoint(hold=0.02)
    plan = BenchPlan(URL, "qwen", concurrency=4, requests=20, warmup=0)
    result = BenchRunner(plan, endpoint, run_id="abc").run()
    assert len(result.timings) == 20 and all(t.ok for t in result.timings)
    assert [t.request_id for t in result.timings] == [f"bench-abc-{n}" for n in range(1, 21)]
    assert endpoint.most_at_once == 4 and not result.interrupted


def test_a_duration_stops_taking_requests_at_its_deadline():
    clock = TickClock()
    plan = BenchPlan(URL, "qwen", concurrency=1, requests=None, duration_s=1.0, warmup=0)
    result = BenchRunner(plan, CountingEndpoint(), clock=clock).run()
    # each request reads the clock 6 times (send, 3 tokens, end, the next ticket): 60 ms
    assert 10 <= len(result.timings) <= 20
    assert all(t.started < result.started + 1.0 for t in result.timings)


def test_the_warmup_is_sent_first_and_not_measured():
    endpoint = CountingEndpoint()
    seen = []
    plan = BenchPlan(URL, "qwen", concurrency=2, requests=3, warmup=2)
    result = BenchRunner(plan, endpoint, run_id="r", on_timing=seen.append).run()
    assert endpoint.ids[:2] == ["bench-r-w1", "bench-r-w2"]
    assert len(result.timings) == 3 and len(seen) == 3
    assert not any("-w" in t.request_id for t in result.timings)


def test_one_client_under_a_fake_clock_is_reproducible_to_the_byte():
    plan = BenchPlan(URL, "qwen", concurrency=1, requests=8, warmup=1,
                     slo=Slo(ttft_ms=15, tpot_ms=15))

    def summary() -> str:
        result = BenchRunner(plan, CountingEndpoint(), clock=TickClock(), run_id="x").run()
        return json.dumps(BenchSummary.of(result, plan.slo).to_json(), sort_keys=True)

    first, second = summary(), summary()
    assert first == second
    assert json.loads(first)["requests"]["completed"] == 8


def test_ctrl_c_stops_the_run_with_what_was_measured():
    """The loop wakes in short steps, so the interrupt reaches it while every client is still
    waiting on a reply that never comes."""
    import _thread

    class Hanging:
        async def open(self, body, headers):
            await asyncio.Event().wait()

    plan = BenchPlan(URL, "qwen", concurrency=2, requests=4, warmup=0)
    threading.Timer(0.3, _thread.interrupt_main).start()
    result = BenchRunner(plan, Hanging()).run()
    assert result.interrupted and result.timings == ()


def test_ctrl_c_during_the_warmup_stops_the_run_too():
    """The warmup is where a cold model loads, for minutes: Ctrl+C there is a clean stop."""
    import _thread

    class Hanging:
        async def open(self, body, headers):
            while True:
                await asyncio.sleep(0.02)

    plan = BenchPlan(URL, "qwen", concurrency=1, requests=4, warmup=1)
    threading.Timer(0.3, _thread.interrupt_main).start()
    result = BenchRunner(plan, Hanging()).run()
    assert result.interrupted and result.timings == ()


def test_a_generator_left_suspended_is_closed_before_the_loop_is():
    """An async generator a run left half-read is finalised on its own loop, not after it."""
    finalised = []
    left = []

    class Leaving(CountingEndpoint):
        async def open(self, body, headers):
            async def orphan():
                try:
                    yield b""
                    yield b""
                finally:
                    finalised.append(True)

            gen = orphan()
            await gen.__anext__()
            left.append(gen)  # still referenced: only the loop's shutdown can close it
            return await super().open(body, headers)

    BenchRunner(BenchPlan(URL, "qwen", concurrency=1, requests=1, warmup=0), Leaving()).run()
    assert finalised == [True] and len(left) == 1


#: What the threaded runner (0.13.0) printed for this plan under the tick clock, its version
#: aside: the asyncio runner must print the same bytes.
GOLDEN = Path(__file__).with_name("runner_golden.jsonl")


def test_the_output_is_byte_identical_to_the_threaded_runners():
    plan = BenchPlan(URL, "qwen", concurrency=1, requests=8, warmup=1,
                     slo=Slo(ttft_ms=15, tpot_ms=15))
    out = io.StringIO()
    report = BenchReport(out, io.StringIO(), quiet=True, per_request=True)
    report.start(plan)
    result = BenchRunner(plan, CountingEndpoint(), clock=TickClock(), run_id="x",
                         on_timing=report.timing).run()
    report.summary(BenchSummary.of(result, plan.slo))
    printed = re.sub(r'"version": "[^"]*"', '"version": "V"', out.getvalue())
    assert printed == GOLDEN.read_text(encoding="utf-8")
