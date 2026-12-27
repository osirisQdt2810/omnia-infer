"""qmlp4's spec: Qwen3-4B-Instruct-2507's MLP (hidden 2560, intermediate 9728, group size 64,
RMSNorm eps 1e-6, from its ``config.json``), both activation dtypes.

    MlpCase    one block's shape (n intermediate, k hidden), group size, dtype
    MlpInputs  h, the norm's weight, and gate, up and down as ``(w, scales, biases)``
    MlpSpec    ``cases``, ``inputs(case, seed)``, ``tolerance(dtype)``
"""

from __future__ import annotations

import dataclasses
from typing import ClassVar

import numpy as np

from omnia_ext.kernels.ops.qmv4.spec import QmvCase, QmvSpec


@dataclasses.dataclass(frozen=True)
class MlpCase:
    n: int
    k: int
    group_size: int
    dtype: str
    eps: float = 1e-6

    @property
    def shape(self) -> tuple[int, int, int]:
        return 1, self.n, self.k

    @property
    def id(self) -> str:
        return f"mlp-{self.n}x{self.k}-g{self.group_size}-{self.dtype}"


@dataclasses.dataclass(frozen=True)
class MlpInputs:
    #: ``(1, k)``.
    h: np.ndarray
    #: ``(k,)``.
    norm_weight: np.ndarray
    gate: tuple[np.ndarray, np.ndarray, np.ndarray]
    up: tuple[np.ndarray, np.ndarray, np.ndarray]
    down: tuple[np.ndarray, np.ndarray, np.ndarray]


class MlpSpec:
    cases: ClassVar[tuple[MlpCase, ...]] = tuple(
        MlpCase(9728, 2560, QmvSpec.GROUP_SIZE, dtype) for dtype in QmvSpec.DTYPES)
    #: ``(rtol, atol)``: the norm, the activation and both products each round to the dtype, and
    #: the outputs reach about 30 (a bf16 step of 0.125 there).
    _TOLERANCE: ClassVar[dict[str, tuple[float, float]]] = {
        "bfloat16": (5e-2, 5e-1), "float16": (1e-2, 5e-2), "float32": (1e-4, 1e-3)}

    def inputs(self, case: MlpCase, seed: int = 0) -> MlpInputs:
        spec, rng = QmvSpec(), np.random.default_rng(seed)

        def matrix(n: int, k: int, offset: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            made = spec.inputs(QmvCase("m", n, k, case.group_size, case.dtype), seed + offset)
            return made.w, made.scales, made.biases

        h = rng.standard_normal((1, case.k)) * 3
        weight = rng.uniform(0.5, 1.5, size=case.k)
        return MlpInputs(QmvSpec.rounded(h, case.dtype), QmvSpec.rounded(weight, case.dtype),
                         matrix(case.n, case.k, 1), matrix(case.n, case.k, 2),
                         matrix(case.k, case.n, 3))

    def tolerance(self, dtype: str) -> tuple[float, float]:
        return self._TOLERANCE[dtype]
