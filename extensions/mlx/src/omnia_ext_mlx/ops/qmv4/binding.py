"""``Qmv4Linear``: the optimisation ``qmv4``, qmv4 on every 4-bit quantised linear of a loaded
model (D41). Its options are its table of the model's ``additional_config`` (``{"qmv4":
{"impl": ...}}``): ``impl`` picks one of qmv4's implementations, ``"reference"`` keeps the
stock path; with none, the declarations choose per shape.

    Qmv4Linear  ``swap(model, dispatcher, where=...)``
"""

from __future__ import annotations

from typing import Any, Callable

from omnia_kernels.core.dispatch import Dispatcher

from omnia_ext_mlx.runtime.optimisation import MlxOptimisation
from omnia_ext_mlx.runtime.registry import REGISTRY


@REGISTRY.register
class Qmv4Linear(MlxOptimisation):
    id = "qmv4"
    ops = ("qmv4",)

    def swap(self, model: Any, dispatcher: Dispatcher,
             where: Callable[[str], bool] = lambda name: True) -> int:
        """Every 4-bit quantised linear of ``model`` whose path ``where`` admits and the
        dispatcher has a kernel for, swapped in place; how many."""
        from mlx.utils import tree_unflatten

        from omnia_ext_mlx.ops.qmv4.layer import ExtQuantizedLinear

        swaps = []
        for name, module in model.named_modules():
            if not where(name):
                continue
            layer = ExtQuantizedLinear.wrap(module, dispatcher)
            if layer is not None:
                swaps.append((name, layer))
        if swaps:
            model.update_modules(tree_unflatten(swaps))
        return len(swaps)
