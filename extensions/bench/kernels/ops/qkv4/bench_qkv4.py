"""qkv4's microbenchmark: a layer's q, k and v projections in one launch after the norm, against
MLX's own norm and three projections.

    python extensions/bench/kernels/ops/qkv4/bench_qkv4.py [--runs 20] [--depth 36]
                                                           [--dtype bfloat16] [--out result.json]
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):  # run as a script from a checkout
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from bench.kernels.harness import ChainBench  # noqa: E402


class Qkv4Bench(ChainBench):
    op = "qkv4"

    def __init__(self, depth: int = 36, dtype: str = "bfloat16") -> None:
        from omnia_ext.kernels.ops.qkv4.metal.splitk import MetalQkv4

        super().__init__(depth, dtype)
        self._kernel = MetalQkv4()

    def layer(self, seed: int) -> dict[str, Any]:
        kv = self.KV_HEADS * self.HEAD_DIM
        return {"norm": self.norm(seed, 1, self.HIDDEN),
                "q": self.matrix(seed, 4, self.HEADS * self.HEAD_DIM, self.HIDDEN),
                "k": self.matrix(seed, 5, kv, self.HIDDEN),
                "v": self.matrix(seed, 6, kv, self.HIDDEN)}

    def stock(self, x: Any, layer: dict[str, Any]) -> Any:
        n = self.mx.fast.rms_norm(x, layer["norm"], self.EPS)
        return self._next(x, *(self.project(n, layer[name]) for name in ("q", "k", "v")))

    def fused(self, x: Any, layer: dict[str, Any]) -> Any:
        return self._next(x, *self._kernel(x, layer["norm"], layer["q"], layer["k"], layer["v"],
                                           eps=self.EPS, group_size=self.GROUP))

    def _next(self, x: Any, q: Any, k: Any, v: Any) -> Any:
        return x + q[..., :self.HIDDEN] + k[..., :1] + v[..., :1]


if __name__ == "__main__":
    sys.exit(Qkv4Bench.main())
