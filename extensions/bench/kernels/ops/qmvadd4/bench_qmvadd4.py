"""qmvadd4's microbenchmark: a projection added to the residual in one launch, against MLX's own
projection and add (attention's last step).

    python extensions/bench/kernels/ops/qmvadd4/bench_qmvadd4.py [--runs 20] [--depth 36]
                                                                 [--dtype bfloat16]
                                                                 [--out result.json]
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):  # run as a script from a checkout
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from bench.kernels.harness import ChainBench  # noqa: E402


class Qmvadd4Bench(ChainBench):
    op = "qmvadd4"

    def __init__(self, depth: int = 36, dtype: str = "bfloat16") -> None:
        from omnia_ext.kernels.ops.qmvadd4.metal.splitk import MetalQmvadd4

        super().__init__(depth, dtype)
        self._kernel = MetalQmvadd4()

    def layer(self, seed: int) -> dict[str, Any]:
        heads = self.HEADS * self.HEAD_DIM
        return {"o": self.matrix(seed, 7, self.HIDDEN, heads),
                "act": self.noise((1, 1, heads), key=seed, spread=0.1)}

    def stock(self, x: Any, layer: dict[str, Any]) -> Any:
        return x + self.project(layer["act"], layer["o"])

    def fused(self, x: Any, layer: dict[str, Any]) -> Any:
        return self._kernel(layer["act"], *layer["o"], x, group_size=self.GROUP)


if __name__ == "__main__":
    sys.exit(Qmvadd4Bench.main())
