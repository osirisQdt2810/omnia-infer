"""``Qwen3FusedDecode``: the optimisation ``qwen3.fused_decode``, kernels' fused ops on a Qwen3
model's decode step (D41): every decoder layer becomes a ``FusedDecoderBlock`` (10 launches a
layer instead of 20 for Qwen3 4B; the attention itself and the KV cache stay stock). The lm_head
stays stock: at 151936 rows MLX's own kernel reads faster than ours. Prompts and batches run
mlx-lm's own path.

Its options (its table of ``additional_config``): ``impl`` as every optimisation's, and
``exact = true``, which picks the implementations bit-identical to the stock ops (MLX's own
summation order; slower) for the three ops that have both.

    Qwen3FusedDecode  ``swap(model, dispatcher)``, ``override(additional_config)``
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar, Mapping

from omnia_kernels.core.dispatch import Dispatcher

from omnia_ext_mlx.runtime.optimisation import MlxOptimisation
from omnia_ext_mlx.runtime.registry import REGISTRY

_LOG = logging.getLogger("omnia_ext_mlx")


@REGISTRY.register
class Qwen3FusedDecode(MlxOptimisation):
    id = "qwen3.fused_decode"
    ops = ("qkv4", "qkrope", "qmvadd4", "qmlp4")
    option_keys = frozenset({"impl", "exact"})
    #: What ``exact = true`` picks: the bit-identical implementations.
    EXACT: ClassVar[Mapping[str, str]] = {"qkv4": "metal_exact", "qmvadd4": "metal_exact",
                                          "qmlp4": "metal_exact"}

    def override(self, additional_config: Mapping[str, Any]) -> dict[str, str]:
        chosen = super().override(additional_config)
        exact = self.options(additional_config).get("exact", False)
        if not isinstance(exact, bool):
            _LOG.warning("additional_config.%s.exact is %r, not true or false: ignored",
                         self.id, exact)
        elif exact:
            chosen.update(self.EXACT)
        return chosen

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
