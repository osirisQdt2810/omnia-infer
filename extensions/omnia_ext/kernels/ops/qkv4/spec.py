"""qkv4's spec: Qwen3-4B-Instruct-2507's attention inputs (hidden 2560; 32 query heads and 8 KV
heads of 128; group size 64; RMSNorm eps 1e-6, from its ``config.json``), both activation
dtypes.

    QkvCase    one shape (nq, nkv, k), group size, dtype
    QkvInputs  x, the norm's weight, and q, k, v as ``(w, scales, biases)``
    QkvSpec    ``cases``, ``inputs(case, seed)``, ``tolerance(dtype)``
"""

from __future__ import annotations

import dataclasses
from typing import ClassVar

import numpy as np

from omnia_ext.kernels.ops.qmv4.spec import QmvCase, QmvSpec


@dataclasses.dataclass(frozen=True)
class QkvCase:
    nq: int
    nkv: int
    k: int
    group_size: int
    dtype: str
    eps: float = 1e-6

    @property
    def shape(self) -> tuple[int, int, int, int]:
        return 1, self.nq, self.nkv, self.k

    @property
    def id(self) -> str:
        return f"qkv-{self.nq}+2x{self.nkv}x{self.k}-g{self.group_size}-{self.dtype}"


@dataclasses.dataclass(frozen=True)
class QkvInputs:
    #: ``(1, k)``.
    x: np.ndarray
    #: ``(k,)``.
    norm_weight: np.ndarray
    #: q, k and v, each ``(w, scales, biases)``.
    projections: tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...]


class QkvSpec:
    cases: ClassVar[tuple[QkvCase, ...]] = tuple(
        QkvCase(4096, 1024, 2560, QmvSpec.GROUP_SIZE, dtype) for dtype in QmvSpec.DTYPES)
    #: ``(rtol, atol)``: the normalised row rounds to the dtype before the products do.
    _TOLERANCE: ClassVar[dict[str, tuple[float, float]]] = {
        "bfloat16": (3e-2, 5e-2), "float16": (5e-3, 1e-2), "float32": (1e-4, 1e-4)}

    def inputs(self, case: QkvCase, seed: int = 0) -> QkvInputs:
        spec, rng = QmvSpec(), np.random.default_rng(seed)
        projections = []
        for offset, n in enumerate((case.nq, case.nkv, case.nkv), start=1):
            made = spec.inputs(QmvCase("p", n, case.k, case.group_size, case.dtype),
                               seed + offset)
            projections.append((made.w, made.scales, made.biases))
        x = rng.standard_normal((1, case.k)) * 3
        weight = rng.uniform(0.5, 1.5, size=case.k)
        return QkvInputs(QmvSpec.rounded(x, case.dtype), QmvSpec.rounded(weight, case.dtype),
                         tuple(projections))

    def tolerance(self, dtype: str) -> tuple[float, float]:
        return self._TOLERANCE[dtype]
