"""``MlxOptimisation``: the engine-side base of an mlx optimisation (D41): applied, it wraps
mlx-lm's loader (``LoadPatch``) so each model it loads has some of its layers swapped, with the
implementations the model's options and the dispatcher choose.

    MlxOptimisation  ``swap(model, dispatcher)`` (abstract) and ``apply(ctx, additional_config)``
"""

from __future__ import annotations

import abc
from typing import Any, Mapping

from omnia_kernels.core.dispatch import Dispatcher
from omnia_kernels.core.extension import EngineContext, Extension

from omnia_ext_mlx.runtime.loader import LoadPatch


class MlxOptimisation(Extension):
    @abc.abstractmethod
    def swap(self, model: Any, dispatcher: Dispatcher) -> int:
        """Swap the layers of a loaded ``model`` this optimisation runs on, in place; how
        many."""

    def apply(self, ctx: EngineContext, additional_config: Mapping[str, Any]) -> bool:
        dispatcher = Dispatcher(ctx.registry, ctx.device, override=self.override(additional_config))
        return LoadPatch(lambda model: self.swap(model, dispatcher), name=self.id).apply()
