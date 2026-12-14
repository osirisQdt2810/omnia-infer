"""qmv4's spec: the cases every implementation is checked and timed on, their inputs, the
tolerance per dtype, and the bytes and FLOPs each case moves (§6.12's one spec per op).

    QmvCase    one shape (n, k), group size and activation dtype
    QmvInputs  one case's inputs, as float32/uint32 numpy arrays exactly representable in the
               case's dtype (an implementation converts them without rounding)
    QmvSpec    ``cases``, ``inputs(case, seed)``, ``tolerance(dtype)``, ``bytes_moved(case)``,
               ``flops(case)``

The shapes are Qwen3-4B-Instruct-2507's decode GEMVs, from its ``config.json`` (hidden 2560,
intermediate 9728, 32 query heads and 8 KV heads of 128, vocabulary 151936), at the revision the
MLX 4-bit weights row pins; group size 64 is that row's quantisation.
"""

from __future__ import annotations

import dataclasses
from typing import ClassVar

import numpy as np


@dataclasses.dataclass(frozen=True)
class QmvCase:
    #: The layer it stands for (``"gate_proj"``).
    layer: str
    #: Output rows.
    n: int
    #: Input columns.
    k: int
    group_size: int
    dtype: str

    @property
    def shape(self) -> tuple[int, int, int]:
        """``(m, n, k)``, as the dispatcher selects on it (one decode row)."""
        return 1, self.n, self.k

    @property
    def id(self) -> str:
        return f"{self.layer}-{self.n}x{self.k}-g{self.group_size}-{self.dtype}"


@dataclasses.dataclass(frozen=True)
class QmvInputs:
    #: ``(1, k)`` activations.
    x: np.ndarray
    #: ``(n, k / 8)`` uint32 words.
    w: np.ndarray
    #: ``(n, k / group_size)`` each.
    scales: np.ndarray
    biases: np.ndarray


#: ``(layer, n, k)``: Qwen3-4B's decode shapes (k/v and gate/up share theirs).
_SHAPES = (("q_proj", 4096, 2560), ("kv_proj", 1024, 2560), ("o_proj", 2560, 4096),
           ("gate_up_proj", 9728, 2560), ("down_proj", 2560, 9728), ("lm_head", 151936, 2560))
_GROUP_SIZE = 64
_DTYPES = ("bfloat16", "float16")


class QmvSpec:
    SHAPES: ClassVar[tuple[tuple[str, int, int], ...]] = _SHAPES
    GROUP_SIZE: ClassVar[int] = _GROUP_SIZE
    DTYPES: ClassVar[tuple[str, ...]] = _DTYPES
    cases: ClassVar[tuple[QmvCase, ...]] = tuple(
        QmvCase(layer, n, k, _GROUP_SIZE, dtype) for layer, n, k in _SHAPES for dtype in _DTYPES)
    #: ``(rtol, atol)``: bf16 and fp16 round the output; float32 only the sum's order.
    _TOLERANCE: ClassVar[dict[str, tuple[float, float]]] = {
        "bfloat16": (2e-2, 1e-2), "float16": (5e-3, 5e-3), "float32": (1e-4, 1e-4)}
    _BYTES: ClassVar[dict[str, int]] = {"bfloat16": 2, "float16": 2, "float32": 4}

    def inputs(self, case: QmvCase, seed: int = 0) -> QmvInputs:
        """Random inputs shaped like a real checkpoint's: uniform 4-bit values, scales near
        what MLX's quantisation of N(0, 0.02) weights gives, biases about -8 scales, and
        N(0, 1) activations; each rounded to ``case.dtype``."""
        rng = np.random.default_rng(seed)
        groups = case.k // case.group_size
        w = rng.integers(0, 2**32, size=(case.n, case.k // 8), dtype=np.uint32)
        scales = rng.uniform(0.004, 0.012, size=(case.n, groups))
        biases = -8 * scales * rng.uniform(0.9, 1.1, size=(case.n, groups))
        x = rng.standard_normal((1, case.k))
        return QmvInputs(self.rounded(x, case.dtype), w, self.rounded(scales, case.dtype),
                         self.rounded(biases, case.dtype))

    def tolerance(self, dtype: str) -> tuple[float, float]:
        return self._TOLERANCE[dtype]

    def bytes_moved(self, case: QmvCase) -> int:
        """What one call reads and writes: the packed weights, a scale and a bias per group,
        the activations and the output."""
        width = self._BYTES[case.dtype]
        groups = case.n * (case.k // case.group_size)
        return case.n * case.k // 2 + 2 * groups * width + (case.k + case.n) * width

    def flops(self, case: QmvCase) -> int:
        return 2 * case.n * case.k

    @staticmethod
    def rounded(values: np.ndarray, dtype: str) -> np.ndarray:
        """``values`` as float32, each rounded to the nearest ``dtype`` value (bf16 by
        round-to-nearest-even on the float32 bits)."""
        as32 = np.asarray(values, dtype=np.float32)
        if dtype == "float16":
            return as32.astype(np.float16).astype(np.float32)
        if dtype == "bfloat16":
            bits = as32.view(np.uint32).astype(np.uint64)
            bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
            return bits.astype(np.uint32).view(np.float32)
        return as32
