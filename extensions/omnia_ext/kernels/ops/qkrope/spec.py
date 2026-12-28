"""qkrope's spec: Qwen3-4B-Instruct-2507's q/k norms and RoPE (32 query and 8 KV heads of 128,
rope_theta 5e6, eps 1e-6, from its ``config.json``), at early and late positions, both dtypes.

    RopeCase    heads, head dim, position, base, dtype
    RopeInputs  q, k and the two norms' weights
    RopeSpec    ``cases``, ``inputs(case, seed)``, ``tolerance(dtype)``
"""

from __future__ import annotations

import dataclasses
from typing import ClassVar

import numpy as np

from omnia_ext.kernels.ops.qmv4.spec import QmvSpec


@dataclasses.dataclass(frozen=True)
class RopeCase:
    hq: int
    hk: int
    d: int
    offset: int
    dtype: str
    base: float = 5e6
    scale: float = 1.0
    eps: float = 1e-6

    @property
    def shape(self) -> tuple[int, int, int, int]:
        return 1, self.hq, self.hk, self.d

    @property
    def id(self) -> str:
        return f"qkrope-{self.hq}+{self.hk}x{self.d}-at{self.offset}-{self.dtype}"


@dataclasses.dataclass(frozen=True)
class RopeInputs:
    q: np.ndarray
    k: np.ndarray
    q_weight: np.ndarray
    k_weight: np.ndarray


class RopeSpec:
    cases: ClassVar[tuple[RopeCase, ...]] = tuple(
        RopeCase(32, 8, 128, offset, dtype) for offset in (0, 7, 4095)
        for dtype in QmvSpec.DTYPES)
    #: ``(rtol, atol)``: the normalised head rounds to the dtype, and the GPU's fast sine and
    #: cosine lose a little at late positions.
    _TOLERANCE: ClassVar[dict[str, tuple[float, float]]] = {
        "bfloat16": (2e-2, 3e-2), "float16": (5e-3, 5e-3), "float32": (1e-3, 1e-3)}

    def inputs(self, case: RopeCase, seed: int = 0) -> RopeInputs:
        rng = np.random.default_rng(seed)

        def rounded(values: np.ndarray) -> np.ndarray:
            return QmvSpec.rounded(values, case.dtype)

        return RopeInputs(rounded(rng.standard_normal((1, case.hq * case.d)) * 3),
                          rounded(rng.standard_normal((1, case.hk * case.d)) * 3),
                          rounded(rng.uniform(0.5, 1.5, size=case.d)),
                          rounded(rng.uniform(0.5, 1.5, size=case.d)))

    def tolerance(self, dtype: str) -> tuple[float, float]:
        return self._TOLERANCE[dtype]
