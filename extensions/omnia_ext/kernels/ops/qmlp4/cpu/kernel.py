"""qmlp4 on the CPU: the reference, rounded to the activations' dtype (what CI checks the
harness with on every host, §6.12; not a fast path).

    CpuQmlp4  ``warmup`` (nothing to build) and ``__call__`` on numpy arrays
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from omnia_ext.kernels.ops.qmlp4.base import Qmlp4Kernel
from omnia_ext.kernels.ops.qmlp4.reference import MlpReference
from omnia_ext.kernels.ops.qmv4.spec import QmvSpec


class CpuQmlp4(Qmlp4Kernel):
    def warmup(self, dtype: str, shape: tuple[int, ...], params: Mapping[str, int]) -> None:
        """Nothing to compile."""

    def __call__(self, h: Any, norm_weight: Any, gate: Sequence[Any], up: Sequence[Any],
                 down: Sequence[Any], *, eps: float, group_size: int, bits: int = 4,
                 dtype: str = "float32") -> np.ndarray:
        if bits != 4:
            raise ValueError(f"qmlp4 takes 4-bit weights, not {bits}-bit")
        arrays = [tuple(np.asarray(a) for a in m) for m in (gate, up, down)]
        out = MlpReference.apply(np.asarray(h), np.asarray(norm_weight), *arrays, eps,
                                 group_size)
        return QmvSpec.rounded(out, dtype)
