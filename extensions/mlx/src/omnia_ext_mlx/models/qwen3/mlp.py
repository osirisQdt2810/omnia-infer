"""``Qwen3MlpQmv4``: the optimisation ``qwen3.qmv4_mlp``, qmv4 on a Qwen3 model's MLP
projections only (gate, up and down: the decode step's largest GEMVs, where the kernel gains
most), leaving the attention's smaller ones stock: 108 custom-kernel calls a step instead of 252
for Qwen3 4B (D41).

    Qwen3MlpQmv4  ``swap(model, dispatcher)``
"""

from __future__ import annotations

from typing import Any, ClassVar

from omnia_kernels.core.dispatch import Dispatcher

from omnia_ext_mlx.ops.qmv4.binding import Qmv4Linear
from omnia_ext_mlx.runtime.optimisation import MlxOptimisation
from omnia_ext_mlx.runtime.registry import REGISTRY


@REGISTRY.register
class Qwen3MlpQmv4(MlxOptimisation):
    id = "qwen3.qmv4_mlp"
    ops = ("qmv4",)
    #: The path segment of a Qwen3 decoder layer's MLP (``model.layers.<n>.mlp.gate_proj``).
    MLP: ClassVar[str] = ".mlp."

    def swap(self, model: Any, dispatcher: Dispatcher) -> int:
        return Qmv4Linear().swap(model, dispatcher, where=lambda name: self.MLP in f".{name}")
