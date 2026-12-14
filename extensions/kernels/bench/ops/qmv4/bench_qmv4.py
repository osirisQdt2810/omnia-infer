"""qmv4's microbenchmark (§6.12 level 2): the Metal implementation against MLX's own
``mx.quantized_matmul(..., bits=4)`` on every shape of the spec, interleaved, JSON out.

    python extensions/kernels/bench/ops/qmv4/bench_qmv4.py [--runs 20] [--dtype bfloat16]
                                               [--peak-gbs 120] [--out result.json]

One run times ``--calls`` calls of one side; runs alternate baseline, candidate, baseline, ...
so drift (heat, other load) hits both. Each call reads its own copy of the weights, enough
copies to exceed the system cache, as a decode step reads each layer's weights once. A shape
passes when the candidate's mean is at most the baseline's mean plus two of the baseline's own
run-to-run standard deviations; a shape the candidate cannot run fails.

    QmvBench   ``run()``: one record per shape and the verdict
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable

if __package__ in (None, ""):  # run as a script from a checkout: extensions/kernels/src
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from omnia_kernels.ops.qmv4.spec import QmvCase, QmvSpec  # noqa: E402


class QmvBench:
    #: Weight copies per shape take at least this many bytes (beyond an M4's system cache).
    WORKING_SET = 256 << 20

    def __init__(self, runs: int = 20, calls: int = 100, dtype: str = "bfloat16",
                 peak_gbs: float = 120.0) -> None:
        import mlx.core as mx
        from omnia_kernels.ops.qmv4.impls.metal.impl import MetalQmv4

        self._mx = mx
        self._kernel = MetalQmv4()
        self.runs, self.calls, self.dtype, self.peak_gbs = runs, calls, dtype, peak_gbs
        self.spec = QmvSpec()

    def run(self) -> dict[str, Any]:
        shapes = [case for case in self.spec.cases if case.dtype == self.dtype]
        records = [self._shape(case) for case in shapes]
        return {"op": "qmv4", "device": self._device(), "dtype": self.dtype, "runs": self.runs,
                "calls_per_run": self.calls, "peak_gbs": self.peak_gbs, "shapes": records,
                "passed": all(record["passed"] for record in records)}

    def _shape(self, case: QmvCase) -> dict[str, Any]:
        mx = self._mx
        dtype = getattr(mx, case.dtype)
        inputs = self.spec.inputs(case, seed=0)
        x = mx.array(inputs.x).astype(dtype)
        one = (mx.array(inputs.w), mx.array(inputs.scales).astype(dtype),
               mx.array(inputs.biases).astype(dtype))
        size = sum(array.nbytes for array in one)
        copies = max(2, -(-self.WORKING_SET // size))
        sets = [tuple(mx.array(array + 0) for array in one) for _ in range(copies)]
        mx.eval(sets)
        gs = case.group_size

        def baseline(i: int):
            w, s, b = sets[i % copies]
            return mx.quantized_matmul(x, w, s, b, transpose=True, group_size=gs, bits=4)

        def candidate(i: int):
            w, s, b = sets[i % copies]
            return self._kernel(x, w, s, b, group_size=gs)

        record: dict[str, Any] = {"case": case.id, "n": case.n, "k": case.k,
                                  "bytes": self.spec.bytes_moved(case)}
        try:
            times = self._interleaved(baseline, candidate)
        except Exception as exc:  # a shape it cannot run is a failure, not a skip
            record.update(passed=False, error=f"{type(exc).__name__}: {exc}")
            return record
        base, cand = times["baseline"], times["candidate"]
        margin = 2 * statistics.stdev(base)
        record.update({
            "baseline_us": self._summary(base, record["bytes"]),
            "candidate_us": self._summary(cand, record["bytes"]),
            "speedup": round(statistics.mean(base) / statistics.mean(cand), 3),
            "margin_us": round(margin, 2),
            "passed": statistics.mean(cand) <= statistics.mean(base) + margin})
        return record

    def _interleaved(self, baseline: Callable, candidate: Callable) -> dict[str, list[float]]:
        times: dict[str, list[float]] = {"baseline": [], "candidate": []}
        for side in (baseline, candidate):  # compile and settle both before timing
            self._time(side)
        for _ in range(self.runs):
            times["baseline"].append(self._time(baseline))
            times["candidate"].append(self._time(candidate))
        return times

    def _time(self, side: Callable) -> float:
        """Microseconds per call over one run; the graph is built before the clock starts, so
        only the GPU's work (and its dispatch) is timed."""
        outs = [side(i) for i in range(self.calls)]
        start = time.perf_counter()
        self._mx.eval(outs)
        return (time.perf_counter() - start) / self.calls * 1e6

    def _summary(self, times: list[float], moved: int) -> dict[str, float]:
        mean = statistics.mean(times)
        gbs = moved / (mean * 1e-6) / 1e9
        return {"mean": round(mean, 2), "stdev": round(statistics.stdev(times), 2),
                "gbs": round(gbs, 1), "percent_of_peak": round(100 * gbs / self.peak_gbs, 1)}

    def _device(self) -> str:
        try:
            name = self._mx.metal.device_info().get("device_name", "")
        except Exception:
            name = ""
        return name or platform.machine()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="qmv4 against mx.quantized_matmul")
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--calls", type=int, default=100)
    parser.add_argument("--dtype", default="bfloat16", choices=QmvSpec.DTYPES)
    parser.add_argument("--peak-gbs", type=float, default=120.0)
    parser.add_argument("--out", help="write the JSON here as well")
    args = parser.parse_args(argv)
    if args.runs < 2:
        parser.error("--runs is at least 2 (the margin is the baseline's standard deviation)")
    result = QmvBench(args.runs, args.calls, args.dtype, args.peak_gbs).run()
    text = json.dumps(result, indent=1)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
