"""What every op's microbenchmark shares (§6.12 level 2): the op's kernel against the stock MLX ops
it replaces, in turns, so that drift (heat, other load) hits both; the clock; the verdict; the
report.

    Harness     ``compare(baseline, candidate)``: both sides in turns
    Comparison  the times of both, the speed-up, the margin, and whether the candidate passes
    ChainBench  an op as decode runs it: a dependent chain, one call a layer, on Qwen3 4B's shapes
    Command     the arguments every benchmark takes; prints the JSON, exits 1 when it did not pass
"""

from __future__ import annotations

import abc
import argparse
import dataclasses
import json
import statistics
import time
from pathlib import Path
from typing import Any, Callable, ClassVar, Optional, Sequence


@dataclasses.dataclass(frozen=True)
class Comparison:
    """Microseconds a call, one number a run."""

    baseline: list[float]
    candidate: list[float]

    @property
    def margin(self) -> float:
        """Two of the baseline's own run-to-run standard deviations."""
        return 2 * statistics.stdev(self.baseline)

    @property
    def speedup(self) -> float:
        return round(statistics.mean(self.baseline) / statistics.mean(self.candidate), 3)

    @property
    def passed(self) -> bool:
        """The candidate's mean is at most the baseline's plus the margin."""
        return (statistics.mean(self.candidate)
                <= statistics.mean(self.baseline) + self.margin)


class Harness:
    #: Seconds of heavy work before the runs (:meth:`_wake`).
    WAKE: ClassVar[float] = 0.3

    def __init__(self, runs: int, calls: int) -> None:
        #: Counted runs of each side, and the calls in one run's graph.
        self.runs, self.calls = runs, calls

    def compare(self, baseline: Callable[[], Any], candidate: Callable[[], Any]) -> Comparison:
        """Each side builds one run's graph; runs alternate baseline, candidate, baseline, ..."""
        times: dict[str, list[float]] = {"baseline": [], "candidate": []}
        for side in (baseline, candidate):  # compile both before timing
            self._time(side)
        self._wake()
        for _ in range(self.runs):
            times["baseline"].append(self._time(baseline))
            times["candidate"].append(self._time(candidate))
        return Comparison(**times)

    def _wake(self) -> None:
        """A GPU with little to do slows its clock down, and a short op alone never brings it back
        up (it read half as slow again); in decode the heavy ops around it do."""
        import mlx.core as mx

        square = mx.random.normal((2048, 2048))
        began = time.perf_counter()
        while time.perf_counter() - began < self.WAKE:
            mx.eval(square @ square)

    def _time(self, side: Callable[[], Any]) -> float:
        """Microseconds a call over one run; the graph is built before the clock starts, so only the
        GPU's work (and its dispatch) is timed."""
        import mlx.core as mx

        graph = side()
        start = time.perf_counter()
        mx.eval(graph)
        return (time.perf_counter() - start) / self.calls * 1e6


class ChainBench(abc.ABC):
    """One op against the stock ops it replaces, as decode runs them. A batch of independent calls
    hides what decode pays (the GPU overlaps them: launch gaps, each kernel's ramp and tail), so a
    run is a dependent chain of ``depth`` calls, one a layer: each call's output feeds the next
    one's input, and each depth has its own weights (the working set of a model's layers, beyond
    the system cache)."""

    #: Qwen3-4B-Instruct-2507: hidden, intermediate, query and KV heads, head dim, group size.
    HIDDEN, INTERMEDIATE, HEADS, KV_HEADS, HEAD_DIM, GROUP = 2560, 9728, 32, 8, 128, 64
    EPS, BASE = 1e-6, 5e6
    op: ClassVar[str]

    def __init__(self, depth: int = 36, dtype: str = "bfloat16") -> None:
        import mlx.core as mx

        self.mx, self.depth, self.dtype = mx, depth, getattr(mx, dtype)

    # -- what an op says of itself --------------------------------------------------------------

    @abc.abstractmethod
    def layer(self, seed: int) -> dict[str, Any]:
        """What one call reads besides the chain's value: its weights."""

    @abc.abstractmethod
    def stock(self, x: Any, layer: dict[str, Any]) -> Any:
        """One call by MLX's own ops, its result shaped to feed the next."""

    @abc.abstractmethod
    def fused(self, x: Any, layer: dict[str, Any]) -> Any:
        """The same by the op's default Metal kernel."""

    def start(self) -> Any:
        """The chain's first value: a layer's hidden state."""
        return self.noise((1, 1, self.HIDDEN), key=7, spread=3)

    # -- weights shaped like a checkpoint's, the same in every run --------------------------------

    def matrix(self, seed: int, offset: int, n: int, k: int) -> tuple:
        """``(w, scales, biases)`` of an ``(n, k)`` 4-bit matrix."""
        mx = self.mx
        w = mx.random.normal((n, k), key=mx.random.key(seed * 16 + offset)) * 0.02
        return mx.quantize(w.astype(self.dtype), group_size=self.GROUP, bits=4)

    def norm(self, seed: int, offset: int, dims: int) -> Any:
        noise = self.mx.random.normal((dims,), key=self.mx.random.key(seed * 16 + offset))
        return (1 + 0.1 * noise).astype(self.dtype)

    def noise(self, shape: tuple[int, ...], *, key: int, spread: float) -> Any:
        mx = self.mx
        return (mx.random.normal(shape, key=mx.random.key(key)) * spread).astype(self.dtype)

    def project(self, x: Any, matrix: tuple) -> Any:
        return self.mx.quantized_matmul(x, *matrix, transpose=True, group_size=self.GROUP, bits=4)

    # -- the run ----------------------------------------------------------------------------------

    def run(self, runs: int = 20) -> dict[str, Any]:
        layers = [self.layer(seed) for seed in range(self.depth)]
        first = self.start()
        self.mx.eval(layers, first)

        def chain(step: Callable[[Any, dict[str, Any]], Any]) -> Callable[[], Any]:
            def graph() -> Any:
                x = first
                for layer in layers:
                    x = step(x, layer)
                return x
            return graph

        found = Harness(runs, self.depth).compare(chain(self.stock), chain(self.fused))
        return {"op": self.op, "depth": self.depth, "runs": runs, "dtype": str(self.dtype),
                "baseline_us": round(statistics.mean(found.baseline), 1),
                "candidate_us": round(statistics.mean(found.candidate), 1),
                "speedup": found.speedup, "margin_us": round(found.margin, 1),
                "passed": found.passed}

    @classmethod
    def main(cls, argv: Optional[Sequence[str]] = None) -> int:
        command = Command(f"{cls.op} against MLX's stock ops")
        command.parser.add_argument("--depth", type=int, default=36)
        args = command.parse(argv)
        return command.finish(cls(args.depth, args.dtype).run(args.runs), args.out)


class Command:
    def __init__(self, description: str) -> None:
        self.parser = argparse.ArgumentParser(description=description)
        self.parser.add_argument("--runs", type=int, default=20)
        self.parser.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16"))
        self.parser.add_argument("--out", help="write the JSON here as well")

    def parse(self, argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
        args = self.parser.parse_args(argv)
        if args.runs < 2:
            self.parser.error("--runs is at least 2 (the margin is the baseline's standard "
                              "deviation)")
        return args

    @staticmethod
    def finish(result: dict[str, Any], out: Optional[str]) -> int:
        text = json.dumps(result, indent=1)
        print(text)
        if out:
            Path(out).write_text(text + "\n", encoding="utf-8")
        return 0 if result["passed"] else 1
