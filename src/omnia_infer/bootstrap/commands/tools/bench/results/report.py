"""``BenchReport``: a run's JSON lines on stdout, and its human table on stderr.

    {"event": "bench_start", ...the plan, "version"}
    {"event": "request", ...one timing}        with --per-request, as each one ends
    {"event": "summary", ...the summary}
    {"event": "overhead", ...}                 with --baseline-url: what the gateway adds

Keys are sorted, so a run under a fixed clock prints the same bytes every time. Every client
runs on the one event loop, so each line is written whole.
"""

from __future__ import annotations

import json
import sys
from typing import TYPE_CHECKING, Optional, TextIO

import omnia_infer

if TYPE_CHECKING:
    from omnia_infer.bootstrap.commands.tools.bench.load.timing import RequestTiming
    from omnia_infer.bootstrap.commands.tools.bench.plan import BenchPlan
    from omnia_infer.bootstrap.commands.tools.bench.results.summary import BenchSummary, Overhead


class BenchReport:
    def __init__(self, out: Optional[TextIO] = None, err: Optional[TextIO] = None, *,
                 quiet: bool = False, per_request: bool = False) -> None:
        """``out``/``err``: stdout and stderr when None; ``quiet``: no table on ``err``;
        ``per_request``: a ``request`` line for each measured request."""
        self._out = out if out is not None else sys.stdout
        self._err = err if err is not None else sys.stderr
        self._quiet = quiet
        self._per_request = per_request

    def start(self, plan: "BenchPlan") -> None:
        self._line({"event": "bench_start", **plan.describe(),
                    "version": omnia_infer.__version__})
        if not self._quiet:
            how_many = (f"{plan.requests} requests" if plan.requests is not None
                        else f"{plan.duration_s:g} s")
            self._say(f"bench: {plan.model} at {plan.url}, {plan.concurrency} at once, "
                      f"{how_many}, {plan.warmup} warmup")

    def timing(self, timing: "RequestTiming") -> None:
        if self._per_request:
            self._line({"event": "request", **timing.to_json()})

    def summary(self, summary: "BenchSummary") -> None:
        self._line({"event": "summary", **summary.to_json()})
        if not self._quiet:
            self._say(summary.text())

    def overhead(self, overhead: "Overhead") -> None:
        self._line({"event": "overhead", **overhead.to_json()})
        if not self._quiet:
            self._say(overhead.text())

    def _line(self, line: dict) -> None:
        self._out.write(json.dumps(line, sort_keys=True) + "\n")
        self._out.flush()

    def _say(self, text: str) -> None:
        self._err.write(text + "\n")
        self._err.flush()
