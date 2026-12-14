"""The fused decode ops' microbenchmark (§6.12 level 2): qkv4, qkrope, qmvadd4 and qmlp4, each
against the stock MLX ops it replaces, on Qwen3 4B's decode shapes, interleaved, JSON out.

    python extensions/kernels/bench/ops/bench_fused.py [--runs 20] [--depth 36]
                                                       [--dtype bfloat16] [--out result.json]

The default implementations are timed (split-k where an op has one). A batch of independent
calls hides what decode pays (the GPU overlaps them: launch gaps, each kernel's ramp and tail),
so each timed run is a dependent chain of ``--depth`` calls, as a decode step runs one per
layer: each call's output feeds the next one's input, and each depth has its own
weights (the working set of the model's layers, beyond the system cache). Runs alternate
baseline, candidate, baseline, ...; an op passes when the candidate's mean is at most the
baseline's plus two of the baseline's run-to-run standard deviations.

    FusedBench  ``run()``: one record per op and the verdict
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable

if __package__ in (None, ""):  # run as a script from a checkout: kernels/src
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

#: Qwen3-4B-Instruct-2507: hidden, intermediate, query and KV heads, head dim, group size.
HIDDEN, INTERMEDIATE, HEADS, KV_HEADS, HEAD_DIM, GROUP = 2560, 9728, 32, 8, 128, 64
EPS, BASE = 1e-6, 5e6


class FusedBench:
    def __init__(self, runs: int = 20, depth: int = 36, dtype: str = "bfloat16") -> None:
        import mlx.core as mx

        self._mx = mx
        self.runs, self.depth, self.dtype = runs, depth, getattr(mx, dtype)

    def run(self) -> dict[str, Any]:
        records = [self._op(name, *self._sides(name))
                   for name in ("qkv4", "qkrope", "qmvadd4", "qmlp4")]
        return {"depth": self.depth, "runs": self.runs, "dtype": str(self.dtype),
                "ops": records, "passed": all(r["passed"] for r in records)}

    # -- the two sides of each op, as chains -------------------------------------------------

    def _sides(self, name: str) -> tuple[Callable, Callable]:
        mx, nn = self._mx, __import__("mlx.nn", fromlist=["nn"])
        layers = [self._layer(i) for i in range(self.depth)]
        mx.eval(layers)
        x0 = (mx.random.normal((1, 1, HIDDEN), key=mx.random.key(7)) * 3).astype(self.dtype)

        def proj(x, m):
            return mx.quantized_matmul(x, *m, transpose=True, group_size=GROUP, bits=4)

        if name == "qkv4":
            from omnia_kernels.ops.qkv4.impls.metal.splitk import MetalQkv4

            fused = MetalQkv4()

            def stock(x, layer):
                n = mx.fast.rms_norm(x, layer["norm"], EPS)
                q, k, v = (proj(n, layer[p]) for p in ("q", "k", "v"))
                return x + q[..., :HIDDEN] + k[..., :1] + v[..., :1]

            def candidate(x, layer):
                q, k, v = fused(x, layer["norm"], layer["q"], layer["k"], layer["v"], eps=EPS,
                                group_size=GROUP)
                return x + q[..., :HIDDEN] + k[..., :1] + v[..., :1]
        elif name == "qkrope":
            from omnia_kernels.ops.qkrope.impls.metal.impl import MetalQkrope

            fused, offset = MetalQkrope(), 1000
            position = mx.array(offset, dtype=mx.int32)
            x0 = (mx.random.normal((1, 1, HEADS * HEAD_DIM), key=mx.random.key(8))
                  * 3).astype(self.dtype)

            def heads(x, weight, count):
                normed = mx.fast.rms_norm(x.reshape(1, 1, count, HEAD_DIM), weight, EPS)
                return mx.fast.rope(normed.transpose(0, 2, 1, 3), HEAD_DIM, traditional=False,
                                    base=BASE, scale=1.0, offset=offset)

            def stock(x, layer):
                q, k = heads(x, layer["qn"], HEADS), heads(layer["k_in"], layer["kn"], KV_HEADS)
                return q.reshape(1, 1, -1) + k[0, 0, 0, :1]

            def candidate(x, layer):
                q, k = fused(x, layer["k_in"], layer["qn"], layer["kn"], position, eps=EPS,
                             base=BASE, scale=1.0, d=HEAD_DIM)
                return q.reshape(1, 1, -1) + k[0, 0, 0, :1]
        elif name == "qmvadd4":
            from omnia_kernels.ops.qmvadd4.impls.metal.splitk import MetalQmvadd4

            fused = MetalQmvadd4()

            def stock(x, layer):
                return x + proj(layer["act_o"], layer["o"])

            def candidate(x, layer):
                return fused(layer["act_o"], *layer["o"], x, group_size=GROUP)
        else:
            from omnia_kernels.ops.qmlp4.impls.metal.splitk import MetalQmlp4

            fused = MetalQmlp4()

            def stock(x, layer):
                n = mx.fast.rms_norm(x, layer["norm"], EPS)
                return x + proj(nn.silu(proj(n, layer["gate"])) * proj(n, layer["up"]),
                                layer["down"])

            def candidate(x, layer):
                return fused(x, layer["norm"], layer["gate"], layer["up"], layer["down"],
                             eps=EPS, group_size=GROUP)

        def chain(step: Callable) -> Callable:
            def run() -> Any:
                x = x0
                for layer in layers:
                    x = step(x, layer)
                return x
            return run

        return chain(stock), chain(candidate)

    def _layer(self, seed: int) -> dict[str, Any]:
        mx = self._mx

        def matrix(n: int, k: int, offset: int) -> tuple:
            w = mx.random.normal((n, k), key=mx.random.key(seed * 16 + offset)) * 0.02
            return mx.quantize(w.astype(self.dtype), group_size=GROUP, bits=4)

        def weight(dims: int, offset: int) -> Any:
            noise = mx.random.normal((dims,), key=mx.random.key(seed * 16 + offset))
            return (1 + 0.1 * noise).astype(self.dtype)

        act = mx.random.normal((1, 1, HEADS * HEAD_DIM), key=mx.random.key(seed)) * 0.1
        k_in = mx.random.normal((1, 1, KV_HEADS * HEAD_DIM), key=mx.random.key(seed + 99)) * 3
        return {"norm": weight(HIDDEN, 1), "qn": weight(HEAD_DIM, 2), "kn": weight(HEAD_DIM, 3),
                "q": matrix(HEADS * HEAD_DIM, HIDDEN, 4), "k": matrix(KV_HEADS * HEAD_DIM,
                                                                     HIDDEN, 5),
                "v": matrix(KV_HEADS * HEAD_DIM, HIDDEN, 6),
                "o": matrix(HIDDEN, HEADS * HEAD_DIM, 7), "act_o": act.astype(self.dtype),
                "k_in": k_in.astype(self.dtype),
                "gate": matrix(INTERMEDIATE, HIDDEN, 8), "up": matrix(INTERMEDIATE, HIDDEN, 9),
                "down": matrix(HIDDEN, INTERMEDIATE, 10)}

    # -- timing ------------------------------------------------------------------------------

    def _op(self, name: str, baseline: Callable, candidate: Callable) -> dict[str, Any]:
        times: dict[str, list[float]] = {"baseline": [], "candidate": []}
        for side in (baseline, candidate):  # compile and settle both
            self._time(side)
        for _ in range(self.runs):
            times["baseline"].append(self._time(baseline))
            times["candidate"].append(self._time(candidate))
        base, cand = times["baseline"], times["candidate"]
        margin = 2 * statistics.stdev(base)
        return {"op": name, "baseline_us": round(statistics.mean(base), 1),
                "candidate_us": round(statistics.mean(cand), 1),
                "speedup": round(statistics.mean(base) / statistics.mean(cand), 3),
                "margin_us": round(margin, 1),
                "passed": statistics.mean(cand) <= statistics.mean(base) + margin}

    def _time(self, side: Callable) -> float:
        """Microseconds per call of one dependent chain (graph built before the clock)."""
        out = side()
        start = time.perf_counter()
        self._mx.eval(out)
        return (time.perf_counter() - start) / self.depth * 1e6


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="the fused decode ops against MLX's stock ones")
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--depth", type=int, default=36)
    parser.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16"))
    parser.add_argument("--out", help="write the JSON here as well")
    args = parser.parse_args(argv)
    if args.runs < 2:
        parser.error("--runs is at least 2 (the margin is the baseline's standard deviation)")
    result = FusedBench(args.runs, args.depth, args.dtype).run()
    text = json.dumps(result, indent=1)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
