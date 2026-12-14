"""``VllmCustomOp``: the engine-side base of an optimisation plugged into vLLM as an
out-of-tree custom op (``CustomOp.register_oot``, §6.12's first extension point; D41).

vLLM registers custom ops once per process, before any model is known, so ``apply`` registers
the replacement class; the class reads its model's options (its table of the model's
``additional_config``, which vLLM carries as ``--additional-config``) when vLLM builds it.

    VllmCustomOp  ``vllm_name``, ``replacement()``, ``apply(ctx, additional_config)``
"""

from __future__ import annotations

import abc
from typing import Any, ClassVar, Mapping

from omnia_kernels.core.extension import EngineContext, Extension

#: The backends a vLLM process runs an op on.
GPU_BACKENDS = ("cuda", "hip")


class VllmCustomOp(Extension):
    #: The vLLM custom op it replaces (``"SiluAndMul"``).
    vllm_name: ClassVar[str] = ""

    @abc.abstractmethod
    def replacement(self) -> type:
        """The class registered in place of :attr:`vllm_name`."""

    def apply(self, ctx: EngineContext, additional_config: Mapping[str, Any]) -> bool:
        """Register the replacement when each of its ops has a GPU implementation; False
        otherwise (vLLM's own op stays)."""
        if not all(any(impl.backend in GPU_BACKENDS for impl in ctx.registry.impls(op))
                   for op in self.ops):
            return False
        from vllm.model_executor.custom_op import CustomOp

        CustomOp.register_oot(self.replacement(), name=self.vllm_name)
        return True
