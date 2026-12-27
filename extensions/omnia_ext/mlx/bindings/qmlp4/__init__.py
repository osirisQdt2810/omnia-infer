"""qmlp4 on mlx: a gated MLP block (its norm and residual included) of one decode row.

    binding.py  Qmlp4Binding: built from the norm and the MLP's three quantised linears
"""

from omnia_ext.mlx.bindings.qmlp4.binding import Qmlp4Binding

__all__ = ["Qmlp4Binding"]
