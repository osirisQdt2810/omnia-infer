"""qmlp4 on Apple GPUs, through MLX's ``mx.fast.metal_kernel``: two launches, bit-identical to
MLX's stock seven (``arithmetic/mlx.h``).

    MetalExactQmlp4  the norm, gate, up and SiLU x mul in one kernel (``exact.metal``), then
                     down and the residual in qmvadd4's exact one; ``warmup`` compiles and runs
                     one shape
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar, Mapping, Sequence

from omnia_ext.kernels.metal.source import MetalSource
from omnia_ext.kernels.ops.qmlp4.base import Qmlp4Kernel
from omnia_ext.kernels.ops.qmvadd4.metal.exact import MetalExactQmvadd4


class MetalExactQmlp4(Qmlp4Kernel):
    #: ``(rows of gate and of up per simdgroup, simdgroups per threadgroup)``.
    SIZING: ClassVar[tuple[int, int]] = (4, 2)

    def __init__(self) -> None:
        import mlx.core as mx

        self._mx = mx
        self._source = MetalSource(Path(__file__).resolve().parent / "exact.metal",
                                   ("arithmetic/mlx.h",))
        self._down = MetalExactQmvadd4()
        self._launches: dict[tuple, tuple] = {}

    def warmup(self, dtype: str, shape: tuple[int, ...], params: Mapping[str, int]) -> None:
        """Compile and run ``shape`` once on zeros (ones for the norm's weight)."""
        mx = self._mx
        _m, n, k = shape
        gs = params["group_size"]
        h = mx.zeros((1, k), dtype=getattr(mx, dtype))
        up = (mx.zeros((n, k // 8), dtype=mx.uint32), mx.zeros((n, k // gs), dtype=h.dtype))
        down = (mx.zeros((k, n // 8), dtype=mx.uint32), mx.zeros((k, n // gs), dtype=h.dtype))
        mx.eval(self(h, mx.ones((k,), dtype=h.dtype), (*up, up[1]), (*up, up[1]),
                     (*down, down[1]), eps=1e-6, group_size=gs))

    def __call__(self, h: Any, norm_weight: Any, gate: Sequence[Any], up: Sequence[Any],
                 down: Sequence[Any], *, eps: float, group_size: int, bits: int = 4) -> Any:
        if bits != 4:
            raise ValueError(f"qmlp4 takes 4-bit weights, not {bits}-bit")
        act = self.activation(h, norm_weight, gate, up, eps=eps, group_size=group_size)
        return self._down(act, *down, h, group_size=group_size)

    def activation(self, h: Any, norm_weight: Any, gate: Sequence[Any], up: Sequence[Any], *,
                   eps: float, group_size: int) -> Any:
        """The first launch alone: ``silu(gate(n)) * up(n)``, ``(..., n)``."""
        key = (h.dtype, gate[0].shape, group_size, float(eps))
        launch = self._launches.get(key) or self._built(key)
        kernel, grid, threadgroup, n = launch
        return kernel(inputs=[h, norm_weight, *gate, *up], grid=grid, threadgroup=threadgroup,
                      output_shapes=[(*h.shape[:-1], n)], output_dtypes=[h.dtype])[0]

    def _built(self, key: tuple) -> tuple:
        dtype, shape, group_size, eps = key
        n, k = shape[0], shape[1] * 8
        rows, simdgroups = self.SIZING
        name = MetalSource.dtype_name(dtype)
        kernel = self._source.kernel(
            f"omnia_qmlp4_exact_{name}_{k}_{group_size}_{rows}_{simdgroups}_"
            f"{MetalSource.float_bits(eps)}",
            {"using T": MetalSource.metal_type(dtype), "constexpr uint K": str(k),
             "constexpr uint GS": str(group_size), "constexpr uint ROWS": str(rows),
             "constexpr uint SG": str(simdgroups),
             "constexpr float EPS": MetalSource.literal(eps)},
            ["h", "nw", "wg", "sg_", "bg", "wu", "su", "bu"], ["act"])
        per_group = rows * simdgroups
        launch = (kernel, (n // per_group * 32 * simdgroups, 1, 1), (32 * simdgroups, 1, 1), n)
        self._launches[key] = launch
        return launch
