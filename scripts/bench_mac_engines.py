#!/usr/bin/env python3
"""Measure the Mac's text engines against each other on one model (1.1, D42): llama.cpp, MLX and
vllm-metal serving Qwen3 4B, each at 1, 4, 8 and 16 concurrent streams, in interleaved runs.

    python scripts/bench_mac_engines.py --home <bench home> --out mac-engines.json

The home is the script's own: each engine's variant of the model is prepared and fetched there
first (``omnia-infer models prepare/fetch <model> --mode gpu`` with ``[backends] "text.gpu" =
["<engine>"]`` in its ``config.toml``). The script then starts ``omnia-infer serve`` on it once
per engine and run, ``[backends]`` naming only that engine (it rewrites ``config.toml``), issues
itself a token, and runs ``omnia-infer bench``'s own runner through the gateway at each
concurrency. The engines take turns in a rotated order (A B C, then B C A, then C A B), so that
a shared machine's slow minutes fall on each in turn; that is also why the table gives ratios
and each figure's spread over the runs.

Each row: decode tokens a second per stream (1000 / TPOT p50) and in total, TTFT p50 and p99
(over every request of every run), the engine's peak memory (the gateway's children, macOS's
own footprint figure, which counts Metal's buffers), the efficiency (per-stream rate over the
roofline rate ``SpeedEstimator.ideal`` gives that engine's variant on this machine: fair across
quantisations), and the ratio to the first engine's. Under it, each engine's seconds from its
server's start to its first answer (what a learner waits for after an idle unload), then D42's
decision rules. ``--json`` re-renders a table from an earlier run's file.
"""

from __future__ import annotations

import abc
import argparse
import dataclasses
import json
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Callable, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from omnia_infer.inference.bench import (  # noqa: E402
    BenchPlan,
    BenchRunner,
    BenchSummary,
    HttpChatEndpoint,
)

MODEL = "qwen3-4b-instruct-2507-q4_k_m"
ENGINES = ("llamacpp", "mlx", "vllm_metal")
CONCURRENCY = (1, 4, 8, 16)


class MemorySampler:
    """The peak memory of a process's descendants, sampled on a thread: for each process the
    larger of its resident size (a mapped GGUF's pages count) and, on macOS, its footprint
    (Metal's buffers count), read with ``proc_pid_rusage`` (a system call: ``top`` would cost
    the engines a core while it samples)."""

    #: ``RUSAGE_INFO_V2``'s fields after its 16-byte UUID, all 64-bit: resident size is the 7th
    #: (index 6), physical footprint the 8th.
    _RESIDENT, _FOOTPRINT = 6, 7

    def __init__(self, root_pid: int, interval_s: float = 1.0) -> None:
        self._root = root_pid
        self._interval = interval_s
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.peak_mib = 0.0

    def __enter__(self) -> MemorySampler:
        self.peak_mib = 0.0
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.peak_mib = max(self.peak_mib, self.sample())
            self._stop.wait(self._interval)

    def sample(self) -> float:
        pids = self.descendants(self._root)
        if not pids:
            return 0.0
        if sys.platform == "darwin":
            return sum(self._darwin(pid) for pid in pids)
        return self._rss(pids)

    @staticmethod
    def descendants(root: int) -> list[int]:
        out = subprocess.run(["ps", "-A", "-o", "pid=,ppid="], capture_output=True, text=True)
        children: dict[int, list[int]] = {}
        for line in out.stdout.splitlines():
            pid, ppid = (int(field) for field in line.split())
            children.setdefault(ppid, []).append(pid)
        found, todo = [], list(children.get(root, ()))
        while todo:
            pid = todo.pop()
            found.append(pid)
            todo.extend(children.get(pid, ()))
        return found

    @classmethod
    def _darwin(cls, pid: int) -> float:
        """``pid``'s larger of resident size and footprint, in MiB; 0 once it is gone."""
        import ctypes

        class RusageInfoV2(ctypes.Structure):
            _fields_ = [("uuid", ctypes.c_uint8 * 16),
                        *((f"field{i}", ctypes.c_uint64) for i in range(30))]

        info = RusageInfoV2()
        libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        if libc.proc_pid_rusage(pid, 2, ctypes.byref(info)) != 0:
            return 0.0
        return max(getattr(info, f"field{cls._RESIDENT}"),
                   getattr(info, f"field{cls._FOOTPRINT}")) / 1024 ** 2

    @staticmethod
    def _rss(pids: list[int]) -> float:
        out = subprocess.run(["ps", "-o", "rss=", "-p", ",".join(map(str, pids))],
                             capture_output=True, text=True).stdout
        return sum(int(kib) for kib in out.split()) / 1024


class BenchTarget(abc.ABC):
    """One engine to measure: started before its round, stopped after it."""

    def __init__(self, engine: str) -> None:
        self.engine = engine

    @property
    @abc.abstractmethod
    def url(self) -> str: ...

    @property
    def api_key(self) -> str:
        return ""

    @property
    def pid(self) -> Optional[int]:
        """The process whose children are the engine (its memory is theirs); None: unknown."""
        return None

    @abc.abstractmethod
    def start(self) -> None:
        """Have it serve; return once it answers."""

    @abc.abstractmethod
    def stop(self) -> None:
        """Stop what :meth:`start` started."""


class UrlTarget(BenchTarget):
    """An endpoint that already serves (an engine started by hand, or a test's fake one)."""

    def __init__(self, engine: str, url: str, api_key: str = "") -> None:
        super().__init__(engine)
        self._url = url
        self._key = api_key

    @property
    def url(self) -> str:
        return self._url

    @property
    def api_key(self) -> str:
        return self._key

    def start(self) -> None:
        """It already serves."""

    def stop(self) -> None:
        """Someone else stops it."""


class GatewayTarget(BenchTarget):
    """``omnia-infer serve`` on the bench home, ``[backends] "text.gpu"`` naming one engine."""

    READY_TIMEOUT_S = 120.0

    def __init__(self, engine: str, home: Path, port: int,
                 cli: Sequence[str] = (sys.executable, "-m", "omnia_infer")) -> None:
        super().__init__(engine)
        self._home = home
        self._port = port
        self._cli = tuple(cli)
        self._process: Optional[subprocess.Popen] = None
        self._key = ""

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._port}"

    @property
    def api_key(self) -> str:
        return self._key

    @property
    def pid(self) -> Optional[int]:
        return self._process.pid if self._process is not None else None

    def start(self) -> None:
        (self._home / "config.toml").write_text(
            f'[backends]\n"text.gpu" = ["{self.engine}"]\n', encoding="utf-8")
        if not self._key:
            issued = subprocess.run(
                [*self._cli, "token", "issue", f"bench-mac-{int(time.time())}", "--home",
                 str(self._home)], capture_output=True, text=True, check=True)
            self._key = issued.stdout.split()[0]
        self._process = subprocess.Popen(
            [*self._cli, "serve", "--home", str(self._home), "--port", str(self._port)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        deadline = time.monotonic() + self.READY_TIMEOUT_S
        while time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=2):
                    return
            except OSError:
                time.sleep(0.5)
        self.stop()
        raise RuntimeError(f"omnia-infer serve did not answer on {self.url} within "
                           f"{self.READY_TIMEOUT_S:.0f} s")

    def stop(self) -> None:
        if self._process is None:
            return
        self._process.terminate()
        try:
            self._process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
        self._process = None


@dataclasses.dataclass(frozen=True)
class Measurement:
    """One engine at one concurrency in one run."""

    engine: str
    concurrency: int
    run: int
    per_stream_tps: Optional[float]
    aggregate_tps: float
    ttft_ms: tuple[float, ...]
    peak_mib: float
    completed: int
    failed: int

    @classmethod
    def of(cls, engine: str, concurrency: int, run: int, summary: BenchSummary,
           peak_mib: float) -> Measurement:
        tpot = statistics.median(summary.tpot) if summary.tpot else None
        return cls(engine, concurrency, run, round(1000 / tpot, 2) if tpot else None,
                   summary.to_json()["throughput"]["output_tokens_per_s"],
                   tuple(round(t, 1) for t in summary.ttft), round(peak_mib),
                   summary.completed, summary.failed)


class MacEngineBench:
    """The interleaved matrix: runs x engines (rotated) x concurrency."""

    #: How long a model may take to load (and retry its load) before a round gives up.
    LOAD_TIMEOUT_S = 300.0

    def __init__(self, targets: Sequence[BenchTarget], *, model: str = MODEL,
                 concurrency: Sequence[int] = CONCURRENCY, runs: int = 3,
                 max_tokens: int = 256, requests: Callable[[int], int] = lambda c: max(6, 2 * c),
                 log: Callable[[str], None] = lambda line: print(line, file=sys.stderr)) -> None:
        self._targets = list(targets)
        self._model = model
        self._concurrency = tuple(concurrency)
        self._runs = runs
        self._max_tokens = max_tokens
        self._requests = requests
        self._log = log
        #: Per engine, each round's seconds from its server's start to its first answer: what a
        #: learner waits for after an idle unload.
        self.load_s: dict[str, list[float]] = {}

    def order(self, run: int) -> list[BenchTarget]:
        """Run ``run``'s order (0-based): the targets rotated by ``run``."""
        shift = run % len(self._targets)
        return self._targets[shift:] + self._targets[:shift]

    def run(self) -> list[Measurement]:
        out = []
        for run in range(self._runs):
            for target in self.order(run):
                began = time.monotonic()
                target.start()
                try:
                    self._load(target)
                    self.load_s.setdefault(target.engine, []).append(
                        round(time.monotonic() - began, 1))
                    for concurrency in self._concurrency:
                        out.append(self._measure(target, concurrency, run))
                        self._log(json.dumps(dataclasses.asdict(out[-1]) | {"ttft_ms": "..."}))
                finally:
                    target.stop()
        return out

    def _load(self, target: BenchTarget) -> None:
        """One request answered before any is measured: the gateway loads a model on its
        first, and a load is not what this measures. A failed load is retried for a while."""
        plan = BenchPlan(url=target.url, model=self._model, mode="gpu", concurrency=1,
                         requests=1, warmup=0, max_tokens=8, timeout_s=self.LOAD_TIMEOUT_S)
        deadline = time.monotonic() + self.LOAD_TIMEOUT_S
        while True:
            endpoint = HttpChatEndpoint(plan.url, target.api_key, mode=plan.mode,
                                        timeout_s=plan.timeout_s)
            if BenchSummary.of(BenchRunner(plan, endpoint).run(), plan.slo).completed:
                return
            if time.monotonic() > deadline:
                raise RuntimeError(f"{target.engine}: no answer within "
                                   f"{self.LOAD_TIMEOUT_S:.0f} s")
            time.sleep(2)

    def _measure(self, target: BenchTarget, concurrency: int, run: int) -> Measurement:
        plan = BenchPlan(url=target.url, model=self._model, mode="gpu", concurrency=concurrency,
                         requests=self._requests(concurrency), warmup=1,
                         max_tokens=self._max_tokens, ignore_eos=True)
        endpoint = HttpChatEndpoint(plan.url, target.api_key, mode=plan.mode)
        if target.pid is None:
            summary = BenchSummary.of(BenchRunner(plan, endpoint).run(), plan.slo)
            return Measurement.of(target.engine, concurrency, run, summary, 0.0)
        with MemorySampler(target.pid) as memory:
            summary = BenchSummary.of(BenchRunner(plan, endpoint).run(), plan.slo)
        return Measurement.of(target.engine, concurrency, run, summary, memory.peak_mib)


@dataclasses.dataclass(frozen=True)
class Row:
    """One engine at one concurrency, over every run."""

    engine: str
    concurrency: int
    per_stream: tuple[float, ...]
    aggregate: tuple[float, ...]
    ttft_p50: Optional[float]
    ttft_p99: Optional[float]
    peak_mib: float
    failed: int

    @staticmethod
    def _percentile(values: Sequence[float], q: float) -> Optional[float]:
        ordered = sorted(values)
        if not ordered:
            return None
        rank = q / 100 * (len(ordered) - 1)
        low = int(rank)
        high = min(low + 1, len(ordered) - 1)
        return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)

    @classmethod
    def of(cls, measurements: Sequence[Measurement]) -> Row:
        first = measurements[0]
        ttft = [t for m in measurements for t in m.ttft_ms]
        return cls(first.engine, first.concurrency,
                   tuple(m.per_stream_tps for m in measurements if m.per_stream_tps),
                   tuple(m.aggregate_tps for m in measurements),
                   cls._percentile(ttft, 50), cls._percentile(ttft, 99),
                   max(m.peak_mib for m in measurements), sum(m.failed for m in measurements))

    @property
    def stream_tps(self) -> Optional[float]:
        return statistics.median(self.per_stream) if self.per_stream else None

    @property
    def total_tps(self) -> float:
        return statistics.median(self.aggregate) if self.aggregate else 0.0


class ResultTable:
    """The rows, the Markdown table and D42's decision rules."""

    #: vllm-metal is recommended to a Mac many people use when, at this concurrency, it serves
    #: this many times the best other engine's total, with a TTFT p99 at most that many times.
    MULTI_USER_CONCURRENCY = 8
    MULTI_USER_TOTAL = 1.3
    MULTI_USER_TTFT = 1.5
    CANDIDATE = "vllm_metal"

    def __init__(self, measurements: Sequence[Measurement],
                 ideal: Optional[dict[str, float]] = None,
                 load_s: Optional[dict[str, list[float]]] = None) -> None:
        groups: dict[tuple[str, int], list[Measurement]] = {}
        for m in measurements:
            groups.setdefault((m.engine, m.concurrency), []).append(m)
        self.engines = list(dict.fromkeys(m.engine for m in measurements))
        self.rows = {key: Row.of(group) for key, group in groups.items()}
        self.ideal = ideal or {}
        self.load_s = load_s or {}

    @staticmethod
    def _spread(values: Sequence[float]) -> str:
        if not values:
            return "n/a"
        mid = statistics.median(values)
        if len(values) == 1:
            return f"{mid:.1f}"
        return f"{mid:.1f} ({min(values):.1f}-{max(values):.1f})"

    @staticmethod
    def _ms(value: Optional[float]) -> str:
        return "n/a" if value is None else f"{value:.0f}"

    def markdown(self) -> str:
        base = self.engines[0]
        lines = ["| Engine | Streams | Decode tok/s per stream | Total tok/s | TTFT p50 ms | "
                 "TTFT p99 ms | Peak memory MiB | Efficiency | Total vs " + base + " |",
                 "|---|---|---|---|---|---|---|---|---|"]
        for (engine, concurrency), row in sorted(
                self.rows.items(), key=lambda kv: (kv[0][1], self.engines.index(kv[0][0]))):
            ideal = self.ideal.get(engine)
            efficiency = (f"{row.stream_tps / ideal:.2f}" if ideal and row.stream_tps
                          else "n/a")
            reference = self.rows.get((base, concurrency))
            ratio = (f"{row.total_tps / reference.total_tps:.2f}x"
                     if reference and reference.total_tps else "n/a")
            failed = f" ({row.failed} failed)" if row.failed else ""
            lines.append(f"| {engine}{failed} | {concurrency} | {self._spread(row.per_stream)} | "
                         f"{self._spread(row.aggregate)} | {self._ms(row.ttft_p50)} | "
                         f"{self._ms(row.ttft_p99)} | {row.peak_mib:.0f} | {efficiency} | "
                         f"{ratio} |")
        if self.load_s:
            lines += ["", "Start to first answer, s: " + "; ".join(
                f"{engine} {self._spread(seconds)}" for engine, seconds in self.load_s.items())]
        return "\n".join(lines)

    def single_stream_order(self) -> list[str]:
        """The engines by their one-stream decode rate, fastest first: the catalog's order."""
        rates = {e: (self.rows[(e, 1)].stream_tps or 0.0) if (e, 1) in self.rows else 0.0
                 for e in self.engines}
        return sorted(self.engines, key=lambda e: -rates[e])

    def multi_user(self) -> Optional[bool]:
        """Whether the candidate meets the multi-user rule; None when it was not measured."""
        n = self.MULTI_USER_CONCURRENCY
        mine = self.rows.get((self.CANDIDATE, n))
        others = [row for (engine, c), row in self.rows.items()
                  if c == n and engine != self.CANDIDATE]
        if mine is None or not others:
            return None
        best = max(others, key=lambda row: row.total_tps)
        if not best.total_tps or best.ttft_p99 is None or mine.ttft_p99 is None:
            return None
        return (mine.total_tps >= self.MULTI_USER_TOTAL * best.total_tps
                and mine.ttft_p99 <= self.MULTI_USER_TTFT * best.ttft_p99)

    def verdict(self) -> str:
        order = self.single_stream_order()
        multi = self.multi_user()
        said = {None: "not measured", True: "met", False: "not met"}[multi]
        return (f"One-stream order (the catalog's): {', '.join(order)}.\n"
                f"{self.CANDIDATE} for a Mac many people use (total at "
                f"{self.MULTI_USER_CONCURRENCY} streams >= {self.MULTI_USER_TOTAL}x the best "
                f"other, TTFT p99 <= {self.MULTI_USER_TTFT}x): {said}.")


class Roofline:
    """Each engine's roofline decode rate for the model on this machine (D40), or nothing."""

    @staticmethod
    def ideal(model: str, engines: Sequence[str]) -> dict[str, float]:
        from omnia_infer.client.schemas.values import Mode
        from omnia_infer.devices.machine import Environment
        from omnia_infer.devices.machine_probe import MachineProbe
        from omnia_infer.inference.catalog import ModelCatalog
        from omnia_infer.inference.catalog.offer.speed import SpeedEstimator

        env = Environment.from_report(MachineProbe().report())
        spec = ModelCatalog().get(model)
        estimator = SpeedEstimator()
        out = {}
        for variant in spec.variants:
            if variant.engine in engines and Mode.GPU in variant.modes:
                rate = estimator.ideal(variant, Mode.GPU, env)
                if rate:
                    out[variant.engine] = rate
        return out


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--home", type=Path, help="the bench home, each engine prepared there")
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--engines", default=",".join(ENGINES))
    parser.add_argument("--concurrency", default=",".join(map(str, CONCURRENCY)))
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--out", type=Path, help="write every measurement here, as JSON")
    parser.add_argument("--json", type=Path, help="render the table of an earlier --out")
    args = parser.parse_args(argv)
    engines = args.engines.split(",")
    load_s: dict[str, list[float]] = {}
    if args.json:
        data = json.loads(args.json.read_text(encoding="utf-8"))
        if isinstance(data, list):  # a file of measurements alone
            data = {"measurements": data}
        measurements = [Measurement(**{**m, "ttft_ms": tuple(m["ttft_ms"])})
                        for m in data["measurements"]]
        load_s = data.get("load_s", {})
    else:
        if args.home is None:
            parser.error("--home is needed to measure (or --json to render)")
        targets = [GatewayTarget(engine, args.home, args.port) for engine in engines]
        matrix = MacEngineBench(
            targets, model=args.model, runs=args.runs, max_tokens=args.max_tokens,
            concurrency=[int(c) for c in args.concurrency.split(",")])
        measurements, load_s = matrix.run(), matrix.load_s
        if args.out:
            args.out.write_text(json.dumps({
                "measurements": [dataclasses.asdict(m) for m in measurements],
                "load_s": load_s}), encoding="utf-8")
    table = ResultTable(measurements, Roofline.ideal(args.model, engines), load_s)
    print(table.markdown())
    print()
    print(table.verdict())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
