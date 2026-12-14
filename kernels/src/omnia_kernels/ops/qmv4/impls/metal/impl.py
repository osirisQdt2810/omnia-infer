"""qmv4 on Apple GPUs, through MLX's own custom-kernel API (``mx.fast.metal_kernel``).

    MetalQmv4  one kernel per (dtype, weight shape, group size), built on first use with its
               constants written into the source; ``warmup`` compiles and runs one shape before
               it serves; ``__call__`` runs one decode row

The constants are written into each kernel's source rather than passed as ``template``
arguments: with mlx 0.29 each template argument costs about 0.6 µs of CPU per call, and a
decode step of Qwen3 4B makes 252 of these calls.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar, Mapping

from omnia_kernels import LIBRARY_ROOT
from omnia_kernels.ops.qmv4.impls.base import Qmv4Impl


class MetalQmv4(Qmv4Impl):
    #: ``(rows per threadgroup, simdgroups splitting k, values a thread reads from a row per
    #: chunk)``, measured on an M4 with bench_qmv4.py: the larger shapes (an lm_head, the MLP,
    #: a k of 4096 or more) keep more of k in flight per row; the smaller ones more rows.
    SMALL: ClassVar[tuple[int, int, int]] = (4, 2, 16)
    LARGE: ClassVar[tuple[int, int, int]] = (2, 4, 32)
    #: An activation dtype's MLX name -> its Metal type.
    _METAL_TYPES: ClassVar[Mapping[str, str]] = {"bfloat16": "bfloat16_t", "float16": "half",
                                                 "float32": "float"}

    def __init__(self) -> None:
        import mlx.core as mx

        self._mx = mx
        self._body = (Path(__file__).resolve().parent / "qmv4.metal").read_text(encoding="utf-8")
        self._header = (LIBRARY_ROOT / "include" / "metal" / "quant.h").read_text(
            encoding="utf-8")
        self._kernels: dict[tuple, Any] = {}

    def warmup(self, dtype: str, shape: tuple[int, ...], params: Mapping[str, int]) -> None:
        """Compile and run ``shape`` once on zeros, so a compile error surfaces here (where the
        dispatcher rejects the implementation) rather than in a request."""
        mx = self._mx
        _m, n, k = shape
        group_size = params["group_size"]
        x = mx.zeros((1, k), dtype=getattr(mx, dtype))
        w = mx.zeros((n, k // 8), dtype=mx.uint32)
        scales = mx.zeros((n, k // group_size), dtype=x.dtype)
        mx.eval(self(x, w, scales, scales, group_size=group_size, bits=4))

    def __call__(self, x: Any, w: Any, scales: Any, biases: Any, *, group_size: int,
                 bits: int = 4) -> Any:
        """``x @ dequantize(w).T`` for one row: ``x`` is ``(..., k)`` holding one row, ``w``
        ``(n, k / 8)`` uint32; the result is ``(..., n)`` in ``x``'s dtype."""
        if bits != 4:
            raise ValueError(f"qmv4 takes 4-bit weights, not {bits}-bit")
        launch = self._kernels.get((x.dtype, w.shape, group_size))
        if launch is None:
            launch = self._built(x.dtype, w.shape, group_size)
        kernel, grid, threadgroup, n = launch
        return kernel(inputs=[x, w, scales, biases], grid=grid, threadgroup=threadgroup,
                      output_shapes=[(*x.shape[:-1], n)], output_dtypes=[x.dtype])[0]

    def sizing(self, n: int, k: int) -> tuple[int, int, int]:
        """The grid's shape for ``(n, k)``: :attr:`LARGE` or :attr:`SMALL`."""
        return self.LARGE if n >= 8192 or k >= 4096 else self.SMALL

    def _built(self, dtype: Any, shape: tuple[int, int], group_size: int) -> tuple:
        """The kernel for one dtype, weight shape and group size, with its grid: cached, since
        a decode step asks for the same few again and again."""
        n, k = shape[0], shape[1] * 8
        rows, simdgroups, vpt = self.sizing(n, k)
        name = str(dtype).rsplit(".", 1)[-1]
        constants = (f"using T = {self._METAL_TYPES[name]};\n"
                     f"constexpr uint K = {k};\nconstexpr uint GS = {group_size};\n"
                     f"constexpr uint ROWS = {rows};\nconstexpr uint SG = {simdgroups};\n"
                     f"constexpr uint VPT = {vpt};\n")
        kernel = self._mx.fast.metal_kernel(
            name=f"omnia_qmv4_{name}_{k}_{group_size}_{rows}_{simdgroups}_{vpt}",
            input_names=["x", "w", "scales", "biases"], output_names=["y"],
            source=constants + self._body, header=self._header)
        launch = (kernel, (n // rows * 32 * simdgroups, 1, 1), (32 * simdgroups, 1, 1), n)
        self._kernels[(dtype, tuple(shape), group_size)] = launch
        return launch
