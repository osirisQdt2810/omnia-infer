"""qmvadd4 on Apple GPUs, through MLX's ``mx.fast.metal_kernel``, bit-identical to MLX's
``quantized_matmul`` then ``add`` (``arithmetic/mlx.h``).

    MetalExactQmvadd4  one kernel per (dtype, k, group size, sizing); ``warmup`` compiles and
                       runs one shape; ``__call__`` runs one decode row, ``project`` the same
                       without the add
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar, Mapping, Optional

from omnia_ext.kernels.metal.source import MetalSource
from omnia_ext.kernels.ops.qmvadd4.base import Qmvadd4Kernel


class MetalExactQmvadd4(Qmvadd4Kernel):
    #: ``(rows per simdgroup, simdgroups per threadgroup)``: MLX's own qmv_fast sizing.
    SIZING: ClassVar[tuple[int, int]] = (4, 2)

    def __init__(self) -> None:
        import mlx.core as mx

        self._mx = mx
        self._source = MetalSource(Path(__file__).resolve().parent / "exact.metal",
                                   ("arithmetic/mlx.h",))
        self._launches: dict[tuple, tuple] = {}

    def warmup(self, dtype: str, shape: tuple[int, ...], params: Mapping[str, int]) -> None:
        """Compile and run ``shape`` once on zeros."""
        mx = self._mx
        _m, n, k = shape
        group_size = params["group_size"]
        x = mx.zeros((1, k), dtype=getattr(mx, dtype))
        w = mx.zeros((n, k // 8), dtype=mx.uint32)
        scales = mx.zeros((n, k // group_size), dtype=x.dtype)
        residual = mx.zeros((1, n), dtype=x.dtype)
        mx.eval(self(x, w, scales, scales, residual, group_size=group_size))

    def __call__(self, x: Any, w: Any, scales: Any, biases: Any, residual: Any, *,
                 group_size: int, bits: int = 4) -> Any:
        return self._run(x, w, scales, biases, residual, group_size, bits)

    def project(self, x: Any, w: Any, scales: Any, biases: Any, *, group_size: int,
                bits: int = 4) -> Any:
        """``x @ dequantize(w).T`` alone, bit-identical to MLX's ``quantized_matmul``."""
        return self._run(x, w, scales, biases, None, group_size, bits)

    def _run(self, x: Any, w: Any, scales: Any, biases: Any, residual: Optional[Any],
             group_size: int, bits: int) -> Any:
        if bits != 4:
            raise ValueError(f"qmvadd4 takes 4-bit weights, not {bits}-bit")
        add = residual is not None
        key = (x.dtype, w.shape, group_size, add)
        launch = self._launches.get(key) or self._built(key)
        kernel, grid, threadgroup, n = launch
        return kernel(inputs=[x, w, scales, biases, residual if add else x], grid=grid,
                      threadgroup=threadgroup, output_shapes=[(*x.shape[:-1], n)],
                      output_dtypes=[x.dtype])[0]

    def _built(self, key: tuple) -> tuple:
        dtype, shape, group_size, add = key
        n, k = shape[0], shape[1] * 8
        rows, simdgroups = self.SIZING
        name = MetalSource.dtype_name(dtype)
        kernel = self._source.kernel(
            f"omnia_qmvadd4_exact_{name}_{k}_{group_size}_{rows}_{simdgroups}_{int(add)}",
            {"using T": MetalSource.metal_type(dtype), "constexpr uint K": str(k),
             "constexpr uint GS": str(group_size), "constexpr uint ROWS": str(rows),
             "constexpr uint SG": str(simdgroups),
             "constexpr bool ADD": "true" if add else "false"},
            ["x", "w", "scales", "biases", "res"], ["y"])
        per_group = rows * simdgroups
        launch = (kernel, (n // per_group * 32 * simdgroups, 1, 1), (32 * simdgroups, 1, 1), n)
        self._launches[key] = launch
        return launch
