"""qmlp4 on Apple GPUs, split-k (``threading/parallel_rows.h``): MLX's own ``rms_norm``, then gate,
up and SiLU x mul in one kernel, then down and the residual in qmvadd4's split-k kernel: three
launches for the stock seven, at more bandwidth than MLX's order; agrees with the stock block
to the dtype's rounding.

    MetalQmlp4  ``warmup`` compiles and runs one shape; ``__call__`` runs one decode row,
                ``activation`` its first two launches
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from omnia_ext.kernels.blocks.metal.threading.parallel_rows import RowGrid
from omnia_ext.kernels.metal.source import MetalSource
from omnia_ext.kernels.ops.qmlp4.base import Qmlp4Kernel
from omnia_ext.kernels.ops.qmvadd4.metal.splitk import MetalQmvadd4


class MetalQmlp4(Qmlp4Kernel):
    def __init__(self) -> None:
        import mlx.core as mx

        self._mx = mx
        self._source = MetalSource(Path(__file__).resolve().parent / "splitk.metal",
                                   ("quantization/four_bit.h", "threading/parallel_rows.h",
                                    "arithmetic/mlx.h"))
        self._down = MetalQmvadd4()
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
        """``silu(gate(n)) * up(n)``, ``n = rms_norm(h)``: ``(..., n)``."""
        normed = self._mx.fast.rms_norm(h, norm_weight, eps)
        key = (h.dtype, gate[0].shape, group_size)
        launch = self._launches.get(key) or self._built(key)
        kernel, grid, threadgroup, n = launch
        return kernel(inputs=[normed, *gate, *up], grid=grid, threadgroup=threadgroup,
                      output_shapes=[(*h.shape[:-1], n)], output_dtypes=[h.dtype])[0]

    def _built(self, key: tuple) -> tuple:
        dtype, shape, group_size = key
        n, k = shape[0], shape[1] * 8
        rows, simdgroups, vpt = RowGrid.of(n, k)
        name = MetalSource.dtype_name(dtype)
        kernel = self._source.kernel(
            f"omnia_qmlp4_{name}_{k}_{group_size}_{rows}_{simdgroups}_{vpt}",
            {"using T": MetalSource.metal_type(dtype), "constexpr uint K": str(k),
             "constexpr uint GS": str(group_size), "constexpr uint ROWS": str(rows),
             "constexpr uint SG": str(simdgroups), "constexpr uint VPT": str(vpt)},
            ["x", "wg", "sg_", "bg", "wu", "su", "bu"], ["act"])
        launch = (kernel, (n // rows * 32 * simdgroups, 1, 1), (32 * simdgroups, 1, 1), n)
        self._launches[key] = launch
        return launch
