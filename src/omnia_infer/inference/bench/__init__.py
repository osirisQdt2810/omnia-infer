"""Layer 1, outside the gateway: measuring any OpenAI-compatible chat endpoint (``omnia-infer
bench``). Stdlib only; imports nothing of ``omnia_infer`` but ``core`` and ``client``.

    plan.py      BenchPlan, Slo, DEFAULT_PROMPT: what a run is asked to do
    workload.py  Workload: what each request sends (a shared prefix per group, if asked)
    endpoint.py  ChatEndpoint (Protocol), HttpChatEndpoint, ChatReply, HttpProtocolError: where
                 requests go, read line by line on one asyncio loop
    timing.py    TimedRequest, RequestTiming: one request's TTFT, tokens and gaps
    runner.py    BenchRunner, BenchResult: the warmup, then clients (tasks) in a closed loop
    summary.py   BenchSummary, Percentiles: TTFT, TPOT, ITL, E2E, throughput, goodput;
                 Overhead: what a gateway adds over its baseline
    report.py    BenchReport: the JSON lines on stdout, the table on stderr
"""

from omnia_infer.inference.bench.endpoint import (
    ChatEndpoint,
    ChatReply,
    HttpChatEndpoint,
    HttpProtocolError,
)
from omnia_infer.inference.bench.plan import DEFAULT_PROMPT, BenchPlan, Slo
from omnia_infer.inference.bench.report import BenchReport
from omnia_infer.inference.bench.runner import BenchResult, BenchRunner
from omnia_infer.inference.bench.summary import BenchSummary, Overhead, Percentiles
from omnia_infer.inference.bench.timing import RequestTiming, TimedRequest
from omnia_infer.inference.bench.workload import Workload

__all__ = ["DEFAULT_PROMPT", "BenchPlan", "BenchReport", "BenchResult", "BenchRunner",
           "BenchSummary", "ChatEndpoint", "ChatReply", "HttpChatEndpoint", "HttpProtocolError",
           "Overhead", "Percentiles", "RequestTiming", "Slo", "TimedRequest", "Workload"]
