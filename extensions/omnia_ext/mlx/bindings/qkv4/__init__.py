"""qkv4 on mlx: an attention's input norm and q, k, v projections of one decode row.

    binding.py  Qkv4Binding: built from the norm and the three quantised linears
"""

from omnia_ext.mlx.bindings.qkv4.binding import Qkv4Binding

__all__ = ["Qkv4Binding"]
