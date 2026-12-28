"""qmv4's microbenchmark (§6.12 level 2): the Metal kernel against MLX's own
``mx.quantized_matmul(..., bits=4)`` on every shape of the spec, interleaved, JSON out.

    python extensions/bench/kernels/ops/qmv4/bench_qmv4.py [--runs 20] [--calls 100]
                                                           [--dtype bfloat16] [--peak-gbs 120]
                                                           [--out result.json]

One run times ``--calls`` calls of one side. Each call reads its own copy of the weights, enough
copies to exceed the system cache, as a decode step reads each layer's weights once. A shape the
candidate cannot run fails.

    QmvBench   ``run()``: one record per shape and the verdict
"""

from __future__ import annotations

import platform
import statistics
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):  # run as a script from a checkout
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from bench.kernels.harness import Command, Harness  # noqa: E402
from omnia_ext.kernels.ops.qmv4.spec import QmvCase, QmvSpec  # noqa: E402


class QmvBench:
    #: Weight copies per shape take at least this many bytes (beyond an M4's system cache).
    WORKING_SET = 256 << 20

    def __init__(self, runs: int = 20, calls: int = 100, dtype: str = "bfloat16",
                 peak_gbs: float = 120.0) -> None:
        import mlx.core as mx
        from omnia_ext.kernels.ops.qmv4.metal.kernel import MetalQmv4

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
        copies = max(2, -(-self.WORKING_SET // sum(array.nbytes for array in one)))
        sets = [tuple(mx.array(array + 0) for array in one) for _ in range(copies)]
        mx.eval(sets)
        gs = case.group_size

        def baseline() -> list[Any]:
            return [mx.quantized_matmul(x, *sets[i % copies], transpose=True, group_size=gs,
                                        bits=4) for i in range(self.calls)]

        def candidate() -> list[Any]:
            return [self._kernel(x, *sets[i % copies], group_size=gs) for i in range(self.calls)]

        record: dict[str, Any] = {"case": case.id, "n": case.n, "k": case.k,
                                  "bytes": self.spec.bytes_moved(case)}
        try:
            found = Harness(self.runs, self.calls).compare(baseline, candidate)
        except Exception as exc:  # a shape it cannot run is a failure, not a skip
            record.update(passed=False, error=f"{type(exc).__name__}: {exc}")
            return record
        record.update({
            "baseline_us": self._summary(found.baseline, record["bytes"]),
            "candidate_us": self._summary(found.candidate, record["bytes"]),
            "speedup": found.speedup, "margin_us": round(found.margin, 2),
            "passed": found.passed})
        return record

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
    command = Command("qmv4 against mx.quantized_matmul")
    command.parser.add_argument("--calls", type=int, default=100)
    command.parser.add_argument("--peak-gbs", type=float, default=120.0)
    args = command.parse(argv)
    return command.finish(QmvBench(args.runs, args.calls, args.dtype, args.peak_gbs).run(),
                          args.out)


if __name__ == "__main__":
    sys.exit(main())
