"""``Qwen3FusedDecode``: the optimisation ``qwen3.fused_decode``, kernels' fused ops on a Qwen3
model's decode step (D41): every decoder layer becomes a ``FusedDecoderBlock`` (about 8 GPU
launches a layer instead of 20 for Qwen3 4B; the attention itself and the KV cache stay
stock). Prompts and batches run mlx-lm's own layers.

    Qwen3FusedDecode  ``swap(model, dispatcher)``
"""

from __future__ import annotations

from typing import Any

from omnia_kernels.core.dispatch import Dispatcher

from omnia_ext_mlx.runtime.optimisation import MlxOptimisation
from omnia_ext_mlx.runtime.registry import REGISTRY


@REGISTRY.register
class Qwen3FusedDecode(MlxOptimisation):
    id = "qwen3.fused_decode"
    ops = ("qkv4", "qkrope", "qmvadd4", "qmlp4")

    def swap(self, model: Any, dispatcher: Dispatcher) -> int:
        """Every Qwen3 decoder layer of ``model`` with a part the dispatcher has kernels for,
        swapped in place; how many."""
        from mlx.utils import tree_unflatten

        from omnia_ext_mlx.models.qwen3.block import FusedDecoderBlock

        swaps = []
        for name, module in model.named_modules():
            block = FusedDecoderBlock.wrap(module, dispatcher)
            if block is not None:
                swaps.append((name, block))
        if swaps:
            model.update_modules(tree_unflatten(swaps))
        return len(swaps)
