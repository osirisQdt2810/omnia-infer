"""``MlxOptimisation``: the engine-side base of an mlx optimisation (D41): applied, it wraps
mlx-lm's loader (``LoadPatch``) so each model it loads has some of its layers swapped, with the
implementations the model's options and the dispatcher choose.

    MlxOptimisation  ``swap(model, dispatcher)`` (abstract) and ``apply(ctx, additional_config)``
    REGISTRY         every op's binding and every model family's wiring, each registered by itself
    discovered()     REGISTRY, with every folder of ``bindings/`` and ``models/`` imported
"""

from __future__ import annotations

import abc
from typing import Any, Mapping

from omnia_ext.base import EngineContext, Optimisation
from omnia_ext.kernels.dispatch import Dispatcher
from omnia_ext.mlx.patches.model_loader import LoadPatch
from omnia_ext.registry import OptimisationRegistry

REGISTRY = OptimisationRegistry("mlx")


def discovered() -> OptimisationRegistry:
    REGISTRY.discover("omnia_ext.mlx.bindings", "omnia_ext.mlx.models")
    return REGISTRY


class MlxOptimisation(Optimisation):
    @abc.abstractmethod
    def swap(self, model: Any, dispatcher: Dispatcher) -> int:
        """Swap the layers of a loaded ``model`` this optimisation runs on, in place; how
        many."""

    def apply(self, ctx: EngineContext, additional_config: Mapping[str, Any]) -> bool:
        dispatcher = Dispatcher(ctx.registry, ctx.device, override=self.override(additional_config))
        return LoadPatch(lambda model: self.swap(model, dispatcher), name=self.id).apply()
