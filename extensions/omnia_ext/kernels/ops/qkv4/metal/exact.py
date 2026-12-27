"""qkv4 on Apple GPUs, through MLX's ``mx.fast.metal_kernel``: one launch, bit-identical to
MLX's stock norm and three projections (``arithmetic/mlx.h``).

    MetalExactQkv4  one kernel per (dtype, shapes, group size, eps); ``warmup`` compiles and
                    runs one shape; ``__call__`` runs one decode row
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar, Mapping, Sequence

from omnia_ext.kernels.metal.source import MetalSource
from omnia_ext.kernels.ops.qkv4.base import Qkv4Kernel


class MetalExactQkv4(Qkv4Kernel):
    #: ``(rows per simdgroup, simdgroups per threadgroup)``.
    SIZING: ClassVar[tuple[int, int]] = (4, 2)

    def __init__(self) -> None:
        import mlx.core as mx

        self._mx = mx
        self._source = MetalSource(Path(__file__).resolve().parent / "exact.metal",
                                   ("arithmetic/mlx.h",))
        self._launches: dict[tuple, tuple] = {}

    def warmup(self, dtype: str, shape: tuple[int, ...], params: Mapping[str, int]) -> None:
        """Compile and run ``shape`` once on zeros (ones for the norm's weight)."""
        mx = self._mx
        _m, nq, nkv, k = shape
        gs = params["group_size"]
        x = mx.zeros((1, k), dtype=getattr(mx, dtype))

        def zeros(n: int) -> tuple[Any, Any, Any]:
            scales = mx.zeros((n, k // gs), dtype=x.dtype)
            return mx.zeros((n, k // 8), dtype=mx.uint32), scales, scales

        mx.eval(self(x, mx.ones((k,), dtype=x.dtype), zeros(nq), zeros(nkv), zeros(nkv),
                     eps=1e-6, group_size=gs))

    def __call__(self, x: Any, norm_weight: Any, q: Sequence[Any], k: Sequence[Any],
                 v: Sequence[Any], *, eps: float, group_size: int,
                 bits: int = 4) -> tuple[Any, Any, Any]:
        if bits != 4:
            raise ValueError(f"qkv4 takes 4-bit weights, not {bits}-bit")
        key = (x.dtype, q[0].shape, k[0].shape[0], group_size, float(eps))
        launch = self._launches.get(key) or self._built(key)
        kernel, grid, threadgroup, nq, nkv = launch
        lead = x.shape[:-1]
        outs = kernel(inputs=[x, norm_weight, *q, *k, *v], grid=grid, threadgroup=threadgroup,
                      output_shapes=[(*lead, nq), (*lead, nkv), (*lead, nkv)],
                      output_dtypes=[x.dtype] * 3)
        return outs[0], outs[1], outs[2]

    def _built(self, key: tuple) -> tuple:
        dtype, q_shape, nkv, group_size, eps = key
        nq, k = q_shape[0], q_shape[1] * 8
        rows, simdgroups = self.SIZING
        name = MetalSource.dtype_name(dtype)
        kernel = self._source.kernel(
            f"omnia_qkv4_exact_{name}_{nq}_{nkv}_{k}_{group_size}_{rows}_{simdgroups}_"
            f"{MetalSource.float_bits(eps)}",
            {"using T": MetalSource.metal_type(dtype), "constexpr uint K": str(k),
             "constexpr uint GS": str(group_size), "constexpr uint ROWS": str(rows),
             "constexpr uint SG": str(simdgroups),
             "constexpr float EPS": MetalSource.literal(eps), "constexpr uint NQ": str(nq),
             "constexpr uint NKV": str(nkv)},
            ["h", "nw", "wq", "sq", "bq", "wk", "sk", "bk", "wv", "sv", "bv"], ["q", "k", "v"])
        per_group = rows * simdgroups
        groups = (nq + 2 * nkv) // per_group
        launch = (kernel, (groups * 32 * simdgroups, 1, 1), (32 * simdgroups, 1, 1), nq, nkv)
        self._launches[key] = launch
        return launch
