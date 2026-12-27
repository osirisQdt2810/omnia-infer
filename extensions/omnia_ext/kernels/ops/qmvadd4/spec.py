"""qmvadd4's spec: Qwen3-4B-Instruct-2507's output projections with their residual (o_proj
2560x4096, and the MLP's down_proj 2560x9728), group size 64, both activation dtypes.

    QmvaddInputs  qmv4's inputs and a residual row
    QmvaddSpec    ``cases``, ``inputs(case, seed)``, ``tolerance(dtype)``
"""

from __future__ import annotations

import dataclasses
from typing import ClassVar

import numpy as np

from omnia_ext.kernels.ops.qmv4.spec import QmvCase, QmvInputs, QmvSpec


@dataclasses.dataclass(frozen=True)
class QmvaddInputs:
    product: QmvInputs
    #: ``(1, n)``.
    residual: np.ndarray


class QmvaddSpec:
    cases: ClassVar[tuple[QmvCase, ...]] = tuple(
        QmvCase(layer, n, k, QmvSpec.GROUP_SIZE, dtype)
        for layer, n, k in (("o_proj", 2560, 4096), ("down_proj", 2560, 9728))
        for dtype in QmvSpec.DTYPES)

    def inputs(self, case: QmvCase, seed: int = 0) -> QmvaddInputs:
        product = QmvSpec().inputs(case, seed)
        residual = np.random.default_rng(seed + 1).standard_normal((1, case.n)) * 4
        return QmvaddInputs(product, QmvSpec.rounded(residual, case.dtype))

    def tolerance(self, dtype: str) -> tuple[float, float]:
        """The product's, with room for the residual's rounding."""
        rtol, atol = QmvSpec().tolerance(dtype)
        return rtol, 4 * atol
