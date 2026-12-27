"""qkrope on Apple GPUs, through MLX's ``mx.fast.metal_kernel``: one launch, bit-identical to
MLX's stock ``rms_norm`` and ``rope`` on q and k (``arithmetic/mlx.h``).

    MetalQkrope  one kernel per (dtype, heads, head dim, eps, base, scale); ``warmup`` compiles
                 and runs one shape; ``__call__`` runs one decode row
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, ClassVar, Mapping

from omnia_ext.kernels.metal.source import MetalSource
from omnia_ext.kernels.ops.qkrope.base import QkropeKernel


class MetalQkrope(QkropeKernel):
    #: Heads (one simdgroup each) per threadgroup.
    HEADS_PER_GROUP: ClassVar[int] = 4

    def __init__(self) -> None:
        import mlx.core as mx

        self._mx = mx
        self._source = MetalSource(Path(__file__).resolve().parent / "qkrope.metal",
                                   ("arithmetic/mlx.h",))
        self._launches: dict[tuple, tuple] = {}

    def warmup(self, dtype: str, shape: tuple[int, ...], params: Mapping[str, int]) -> None:
        """Compile and run ``shape`` once on zeros, at Qwen3's base."""
        mx = self._mx
        _m, hq, hk, d = shape
        dt = getattr(mx, dtype)
        ones = mx.ones((d,), dtype=dt)
        mx.eval(self(mx.zeros((1, hq * d), dtype=dt), mx.zeros((1, hk * d), dtype=dt), ones,
                     ones, mx.array(0, dtype=mx.int32), eps=1e-6, base=5e6, scale=1.0, d=d))

    def __call__(self, q: Any, k: Any, q_weight: Any, k_weight: Any, offset: Any, *,
                 eps: float, base: float, scale: float, d: int) -> tuple[Any, Any]:
        hq, hk = q.size // d, k.size // d
        key = (q.dtype, hq, hk, d, float(eps), float(base), float(scale))
        launch = self._launches.get(key) or self._built(key)
        kernel, grid, threadgroup = launch
        outs = kernel(inputs=[q, k, q_weight, k_weight, offset], grid=grid,
                      threadgroup=threadgroup, output_shapes=[(1, hq, 1, d), (1, hk, 1, d)],
                      output_dtypes=[q.dtype, q.dtype])
        return outs[0], outs[1]

    def _built(self, key: tuple) -> tuple:
        dtype, hq, hk, d, eps, base, scale = key
        per_group = self.HEADS_PER_GROUP
        # MLX passes std::log2 of its float base, rounded to float.
        log2_base = math.log2(MetalSource.rounded32(base))
        name = MetalSource.dtype_name(dtype)
        kernel = self._source.kernel(
            f"omnia_qkrope_{name}_{hq}_{hk}_{d}_{per_group}_{MetalSource.float_bits(eps)}_"
            f"{MetalSource.float_bits(log2_base)}_{MetalSource.float_bits(scale)}",
            {"using T": MetalSource.metal_type(dtype), "constexpr uint D": str(d),
             "constexpr uint HQ": str(hq), "constexpr uint HK": str(hk),
             "constexpr uint SGS": str(per_group),
             "constexpr float EPS": MetalSource.literal(eps),
             "constexpr float LOG2_BASE": MetalSource.literal(log2_base),
             "constexpr float SCALE": MetalSource.literal(scale)},
            ["q", "k", "qw", "kw", "offset"], ["qo", "ko"])
        groups = -(-(hq + hk) // per_group)
        launch = (kernel, (groups * 32 * per_group, 1, 1), (32 * per_group, 1, 1))
        self._launches[key] = launch
        return launch
