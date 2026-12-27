"""qkrope's microbenchmark: q's and k's heads normalised and rotated in one launch, against MLX's
own two norms and two RoPEs.

    python extensions/bench/kernels/ops/qkrope/bench_qkrope.py [--runs 20] [--depth 36]
                                                               [--dtype bfloat16]
                                                               [--out result.json]
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, ClassVar

if __package__ in (None, ""):  # run as a script from a checkout
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from bench.kernels.harness import ChainBench  # noqa: E402


class QkropeBench(ChainBench):
    op = "qkrope"
    #: The position decode is at.
    OFFSET: ClassVar[int] = 1000

    def __init__(self, depth: int = 36, dtype: str = "bfloat16") -> None:
        from omnia_ext.kernels.ops.qkrope.metal.kernel import MetalQkrope

        super().__init__(depth, dtype)
        self._kernel = MetalQkrope()
        self._position = self.mx.array(self.OFFSET, dtype=self.mx.int32)

    def start(self) -> Any:
        """q as its projection gives it."""
        return self.noise((1, 1, self.HEADS * self.HEAD_DIM), key=8, spread=3)

    def layer(self, seed: int) -> dict[str, Any]:
        return {"qn": self.norm(seed, 2, self.HEAD_DIM), "kn": self.norm(seed, 3, self.HEAD_DIM),
                "k_in": self.noise((1, 1, self.KV_HEADS * self.HEAD_DIM), key=seed + 99, spread=3)}

    def stock(self, x: Any, layer: dict[str, Any]) -> Any:
        return self._next(self._heads(x, layer["qn"], self.HEADS),
                          self._heads(layer["k_in"], layer["kn"], self.KV_HEADS))

    def fused(self, x: Any, layer: dict[str, Any]) -> Any:
        return self._next(*self._kernel(x, layer["k_in"], layer["qn"], layer["kn"],
                                        self._position, eps=self.EPS, base=self.BASE, scale=1.0,
                                        d=self.HEAD_DIM))

    def _heads(self, x: Any, weight: Any, count: int) -> Any:
        fast = self.mx.fast
        normed = fast.rms_norm(x.reshape(1, 1, count, self.HEAD_DIM), weight, self.EPS)
        return fast.rope(normed.transpose(0, 2, 1, 3), self.HEAD_DIM, traditional=False,
                         base=self.BASE, scale=1.0, offset=self.OFFSET)

    @staticmethod
    def _next(q: Any, k: Any) -> Any:
        return q.reshape(1, 1, -1) + k[0, 0, 0, :1]


if __name__ == "__main__":
    sys.exit(QkropeBench.main())
