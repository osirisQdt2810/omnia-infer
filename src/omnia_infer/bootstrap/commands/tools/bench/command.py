"""``omnia-infer bench``: measure an OpenAI-compatible chat endpoint (this gateway or any other):
TTFT, TPOT, inter-token latency, end-to-end latency, throughput and, given an SLO, goodput.

With ``--baseline-url`` the same plan runs first against that endpoint (the engine behind the
gateway, say), then against ``--url``, and an ``overhead`` line says what the gateway adds.

It needs no home and starts no server. The key comes from ``OMNIA_INFER_API_KEY`` only, never
from a flag, which other users of a shared machine could read in its process list.

Exit codes: 0 done; 1 ``bench_failed`` (no request succeeded); 2 a usage mistake; 130
interrupted (the summary of what was measured is still printed).
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import os
from pathlib import Path
from typing import ClassVar

from omnia_infer.bootstrap.commands.base import Command, Failure
from omnia_infer.bootstrap.commands.node.serve.command import DEFAULT_PORT

#: The exit code of a run stopped by Ctrl+C, as a shell's own.
INTERRUPTED = 130


class BenchCommand(Command):
    """Sends a closed loop of streamed chat requests and reports what it measured."""

    name = "bench"
    help = "measure TTFT, TPOT, throughput and goodput of an OpenAI-compatible endpoint"
    homed = False
    API_KEY_ENV: ClassVar[str] = "OMNIA_INFER_API_KEY"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--url", default=f"http://127.0.0.1:{DEFAULT_PORT}",
                            help="the endpoint's base URL (/v1/chat/completions is added)")
        parser.add_argument("--model", required=True, help="the model id to ask for")
        parser.add_argument("--mode", choices=("cpu", "gpu"),
                            help="send X-Omnia-Mode (omnia-infer gateways only)")
        parser.add_argument("--concurrency", type=int, default=4,
                            help="requests in flight at once (default 4)")
        count = parser.add_mutually_exclusive_group()
        count.add_argument("--requests", type=int,
                           help="how many requests to measure (default 32)")
        count.add_argument("--duration", type=float, metavar="SECONDS",
                           help="measure for this long instead")
        parser.add_argument("--warmup", type=int, default=1,
                            help="requests sent first and not measured, the model's load "
                                 "among them (default 1)")
        prompt = parser.add_mutually_exclusive_group()
        prompt.add_argument("--prompt", help="the prompt every request sends")
        prompt.add_argument("--prompt-file", help="a file holding the prompt")
        parser.add_argument("--max-tokens", type=int, default=128)
        parser.add_argument("--shared-prefix", type=int, default=0, metavar="CHARS",
                            help="start each request with a system prompt this long, shared "
                                 "by its group (default 0: none)")
        parser.add_argument("--prefix-groups", type=int, default=1, metavar="N",
                            help="how many different shared prompts, drawn in a fixed "
                                 "pseudo-random order (default 1)")
        parser.add_argument("--conversations", type=int, default=0, metavar="N",
                            help="multi-turn chats: each request is the next turn of one of N "
                                 "conversations, carrying its history (default 0: none)")
        parser.add_argument("--turns", type=int, default=8, metavar="T",
                            help="turns a conversation grows to before it starts again "
                                 "(default 8)")
        parser.add_argument("--turn-chars", type=int, default=600, metavar="C",
                            help="characters of user text, and of reply, per turn "
                                 "(default 600)")
        parser.add_argument("--ignore-eos", action="store_true",
                            help="ask the engine to write all max tokens (vLLM, llama.cpp)")
        parser.add_argument("--timeout", type=float, default=600.0, metavar="SECONDS",
                            help="the longest one request may take (default 600)")
        parser.add_argument("--slo-ttft-ms", type=float, help="goodput's bound on TTFT")
        parser.add_argument("--slo-tpot-ms", type=float, help="goodput's bound on TPOT")
        parser.add_argument("--per-request", action="store_true",
                            help="a JSON line for each request as it ends")
        parser.add_argument("--quiet", action="store_true",
                            help="no table on stderr: the JSON lines only")
        parser.add_argument("--baseline-url", metavar="URL",
                            help="run the same plan against this endpoint first (the engine "
                                 "behind the gateway), and report what --url adds")

    def run(self, args: argparse.Namespace) -> int:
        from omnia_infer.bootstrap.commands.tools.bench.plan import DEFAULT_PROMPT, BenchPlan, Slo
        from omnia_infer.bootstrap.commands.tools.bench.results.report import BenchReport
        from omnia_infer.bootstrap.commands.tools.bench.results.summary import Overhead

        try:
            prompt = (Path(args.prompt_file).read_text(encoding="utf-8") if args.prompt_file
                      else args.prompt or DEFAULT_PROMPT)
        except (OSError, UnicodeDecodeError) as exc:
            return Failure.usage(f"cannot read --prompt-file {args.prompt_file}: {exc}").report()
        requests = (args.requests if args.requests is not None or args.duration is not None
                    else 32)
        try:
            plan = BenchPlan(url=args.url, model=args.model, mode=args.mode or "",
                             concurrency=args.concurrency, requests=requests,
                             duration_s=args.duration, warmup=args.warmup, prompt=prompt,
                             max_tokens=args.max_tokens, ignore_eos=args.ignore_eos,
                             timeout_s=args.timeout,
                             slo=Slo(ttft_ms=args.slo_ttft_ms, tpot_ms=args.slo_tpot_ms),
                             per_request=args.per_request, shared_prefix=args.shared_prefix,
                             prefix_groups=args.prefix_groups,
                             conversations=args.conversations, turns=args.turns,
                             turn_chars=args.turn_chars)
        except ValueError as exc:
            return Failure.usage(str(exc)).report()
        report = BenchReport(quiet=args.quiet, per_request=plan.per_request)
        baseline = None
        if args.baseline_url:
            base_plan = dataclasses.replace(plan, url=args.baseline_url, mode="")
            result, baseline = self._measure(base_plan, report)
            if result.interrupted:
                return INTERRUPTED
        result, summary = self._measure(plan, report)
        if result.interrupted:
            return INTERRUPTED
        if baseline is not None:
            # A run with nothing measured cannot be compared: its summary already says so.
            with contextlib.suppress(ValueError):
                report.overhead(Overhead.of(baseline, summary))
        if summary.completed == 0:
            errors = ", ".join(f"{code} {n}" for code, n in summary.errors.items()) or "none"
            return Failure(f"no request to {plan.url} succeeded (errors: {errors})",
                           code="bench_failed").report()
        return 0

    def _measure(self, plan, report) -> tuple:
        """One run of ``plan``: its result and its summary, both reported."""
        from omnia_infer.bootstrap.commands.tools.bench.load.endpoint import HttpChatEndpoint
        from omnia_infer.bootstrap.commands.tools.bench.load.runner import BenchRunner
        from omnia_infer.bootstrap.commands.tools.bench.results.summary import BenchSummary

        endpoint = HttpChatEndpoint(plan.url, os.environ.get(self.API_KEY_ENV, ""),
                                    mode=plan.mode, timeout_s=plan.timeout_s)
        report.start(plan)
        result = BenchRunner(plan, endpoint, on_timing=report.timing).run()
        summary = BenchSummary.of(result, plan.slo)
        report.summary(summary)
        return result, summary
