"""Qwen3 on mlx.

    mlp.py     Qwen3MlpQmv4: the optimisation ``qwen3.qmv4_mlp`` (qmv4 on the MLP only)
    decode.py  Qwen3FusedDecode: the optimisation ``qwen3.fused_decode`` (the fused ops on every
               decoder layer's decode step)
    block.py   FusedDecoderBlock: the decoder layer it swaps in
"""

from omnia_ext_mlx.models.qwen3.decode import Qwen3FusedDecode
from omnia_ext_mlx.models.qwen3.mlp import Qwen3MlpQmv4

__all__ = ["Qwen3FusedDecode", "Qwen3MlpQmv4"]
