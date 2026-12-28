"""qmlp4's microbenchmark: a layer's whole MLP in two launches, against MLX's own norm, three
projections, SiLU, product and add.

    python extensions/bench/kernels/ops/qmlp4/bench_qmlp4.py [--runs 20] [--depth 36]
                                                             [--dtype bfloat16] [--out result.json]
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):  # run as a script from a checkout
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from bench.kernels.harness import ChainBench  # noqa: E402


class Qmlp4Bench(ChainBench):
    op = "qmlp4"

    def __init__(self, depth: int = 36, dtype: str = "bfloat16") -> None:
        from omnia_ext.kernels.ops.qmlp4.metal.splitk import MetalQmlp4

        super().__init__(depth, dtype)
        self._kernel = MetalQmlp4()

    def layer(self, seed: int) -> dict[str, Any]:
        return {"norm": self.norm(seed, 1, self.HIDDEN),
                "gate": self.matrix(seed, 8, self.INTERMEDIATE, self.HIDDEN),
                "up": self.matrix(seed, 9, self.INTERMEDIATE, self.HIDDEN),
                "down": self.matrix(seed, 10, self.HIDDEN, self.INTERMEDIATE)}

    def stock(self, x: Any, layer: dict[str, Any]) -> Any:
        import mlx.nn as nn

        n = self.mx.fast.rms_norm(x, layer["norm"], self.EPS)
        gate, up = self.project(n, layer["gate"]), self.project(n, layer["up"])
        return x + self.project(nn.silu(gate) * up, layer["down"])

    def fused(self, x: Any, layer: dict[str, Any]) -> Any:
        return self._kernel(x, layer["norm"], layer["gate"], layer["up"], layer["down"],
                            eps=self.EPS, group_size=self.GROUP)


if __name__ == "__main__":
    sys.exit(Qmlp4Bench.main())
