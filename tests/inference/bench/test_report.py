"""``BenchReport``: the event lines' shapes; each request line whole under eight threads; quiet
leaves only the JSON."""

from __future__ import annotations

import io
import json
import threading

import omnia_infer
from omnia_infer.inference.bench.plan import BenchPlan, Slo
from omnia_infer.inference.bench.report import BenchReport
from omnia_infer.inference.bench.runner import BenchResult
from omnia_infer.inference.bench.summary import BenchSummary
from omnia_infer.inference.bench.timing import RequestTiming

PLAN = BenchPlan("http://127.0.0.1:8721", "qwen")
TIMING = RequestTiming("bench-x-1", "bench-x-1", True, 200, "", 0.0, 0.1, 1.0, 10,
                       (0.1,) * 9)


def _lines(out):
    return [json.loads(line) for line in out.getvalue().splitlines()]


def test_the_start_request_and_summary_lines():
    out, err = io.StringIO(), io.StringIO()
    report = BenchReport(out, err, per_request=True)
    report.start(PLAN)
    report.timing(TIMING)
    report.summary(BenchSummary.of(BenchResult((TIMING,), 0.0, 1.0, False), Slo()))
    start, request, summary = _lines(out)
    assert start["event"] == "bench_start" and start["model"] == "qwen"
    assert start["version"] == omnia_infer.__version__
    assert request == {"event": "request", **TIMING.to_json()}
    assert summary["event"] == "summary" and summary["requests"]["completed"] == 1
    assert "bench: qwen" in err.getvalue() and "TTFT ms" in err.getvalue()


def test_without_per_request_there_is_no_request_line():
    out = io.StringIO()
    BenchReport(out, io.StringIO()).timing(TIMING)
    assert out.getvalue() == ""


def test_quiet_writes_nothing_on_stderr():
    out, err = io.StringIO(), io.StringIO()
    report = BenchReport(out, err, quiet=True)
    report.start(PLAN)
    report.summary(BenchSummary.of(BenchResult((), 0.0, 1.0, False), Slo()))
    assert err.getvalue() == "" and len(_lines(out)) == 2


class ChoppyStream(io.StringIO):
    """Writes in two halves with a pause between, to interleave unguarded writers."""

    def write(self, text):
        half = len(text) // 2
        super().write(text[:half])
        threading.Event().wait(0.0005)
        return super().write(text[half:])


def test_each_line_stays_whole_under_eight_threads():
    out = ChoppyStream()
    report = BenchReport(out, io.StringIO(), per_request=True)
    threads = [threading.Thread(target=lambda: [report.timing(TIMING) for _ in range(25)])
               for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    lines = _lines(out)
    assert len(lines) == 200 and all(line["request_id"] == "bench-x-1" for line in lines)
