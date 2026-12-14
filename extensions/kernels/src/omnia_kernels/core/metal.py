"""What every Metal implementation built on MLX's ``mx.fast.metal_kernel`` shares (§6.12, D41).

    MetalSource  one kernel body and its headers (``include/metal/``), built once per set of
                 constants written into the source (a template argument costs about 0.6 µs of
                 CPU a call with mlx 0.29); ``literal(value)`` writes a float32 exactly
    SplitkSizing the grid of a split-k kernel for a matrix's shape

MLX is imported only when a source is built, so the registry loads on any host.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any, ClassVar, Mapping, Sequence

from omnia_kernels import LIBRARY_ROOT


class MetalSource:
    #: An activation dtype's MLX name -> its Metal type.
    METAL_TYPES: ClassVar[Mapping[str, str]] = {"bfloat16": "bfloat16_t", "float16": "half",
                                                "float32": "float"}

    def __init__(self, body: Path, headers: Sequence[str] = ("mlx_exact.h",)) -> None:
        self._body = body.read_text(encoding="utf-8")
        self._header = "".join((LIBRARY_ROOT / "include" / "metal" / name).read_text(
            encoding="utf-8") for name in headers)
        self._built: dict[tuple, Any] = {}

    def kernel(self, name: str, constants: Mapping[str, str], inputs: Sequence[str],
               outputs: Sequence[str]) -> Any:
        """The kernel for these constants (``{"constexpr uint K": "2560", "using T":
        "bfloat16_t"}``), built on first use and cached."""
        key = (name, tuple(constants.items()))
        built = self._built.get(key)
        if built is None:
            import mlx.core as mx

            prelude = "".join(f"{decl} = {value};\n" for decl, value in constants.items())
            built = mx.fast.metal_kernel(name=name, input_names=list(inputs),
                                         output_names=list(outputs), source=prelude + self._body,
                                         header=self._header)
            self._built[key] = built
        return built

    @classmethod
    def metal_type(cls, dtype: Any) -> str:
        """``mx.bfloat16`` (or ``"bfloat16"``) as its Metal type."""
        return cls.METAL_TYPES[cls.dtype_name(dtype)]

    @staticmethod
    def dtype_name(dtype: Any) -> str:
        return str(dtype).rsplit(".", 1)[-1]

    @staticmethod
    def rounded32(value: float) -> float:
        """``value`` rounded to float32 (and back)."""
        return struct.unpack("<f", struct.pack("<f", value))[0]

    @staticmethod
    def float_bits(value: float) -> str:
        """``value`` rounded to float32, its bits in hex (``"358637bd"`` for 1e-6)."""
        return f"{struct.unpack('<I', struct.pack('<f', value))[0]:08x}"

    @classmethod
    def literal(cls, value: float) -> str:
        """``value`` rounded to float32, as a Metal expression of exactly those bits."""
        return f"as_type<float>(0x{cls.float_bits(value)}u)"


class SplitkSizing:
    """The grid of a split-k kernel (``include/metal/splitk.h``) for an ``(n, k)`` matrix:
    ``(rows per threadgroup, simdgroups per threadgroup, values a thread reads per chunk)``,
    from chains of Qwen3 4B's real MLP and attention blocks on an M4: the wide matrices (an
    MLP's gate and up together, an lm_head) two rows by four simdgroups, the long ones (down,
    o_proj) two rows by eight, the rest (q, k and v together) four rows by eight."""

    WIDE: ClassVar[tuple[int, int, int]] = (2, 4, 16)
    LONG: ClassVar[tuple[int, int, int]] = (2, 8, 16)
    OTHER: ClassVar[tuple[int, int, int]] = (4, 8, 16)

    @classmethod
    def of(cls, n: int, k: int) -> tuple[int, int, int]:
        if n >= 8192:
            return cls.WIDE
        if k >= 4096:
            return cls.LONG
        return cls.OTHER
