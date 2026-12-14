"""qmv4 on mlx: a 4-bit quantised linear's single-row call.

    layer.py    ExtQuantizedLinear: the swapped layer
    embedding.py  ExtQuantizedEmbedding: a tied embedding whose lm_head row runs qmv4
    binding.py  Qmv4Linear: the optimisation ``qmv4`` (every such layer)
"""

from omnia_ext_mlx.ops.qmv4.binding import Qmv4Linear

__all__ = ["Qmv4Linear"]
