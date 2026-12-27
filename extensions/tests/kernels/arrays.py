"""Helpers shared by the ops' tests (beside ``conftest.py``, so importable from every test).

    MX           ``mlx.core`` where MLX and a Metal device are, else None
    needs_metal  skips a test without them (CI prints which ran)
    quantised    MLX's own 4-bit quantisation of random weights: ``(w, scales, biases)``
    to_numpy     an mx array as float32 numpy (uint32 stays)
"""

from __future__ import annotations

import numpy as np
import pytest


def _metal():
    try:
        import mlx.core as mx
    except ImportError:
        return None
    return mx if mx.metal.is_available() else None


MX = _metal()
needs_metal = pytest.mark.skipif(MX is None, reason="no MLX with a Metal device here")


def quantised(n: int, k: int, dtype, seed: int, group_size: int = 64):
    """``(n, k)`` N(0, 0.02) weights in ``dtype``, quantised by ``mx.quantize``."""
    weights = MX.random.normal((n, k), key=MX.random.key(seed)) * 0.02
    return MX.quantize(weights.astype(dtype), group_size=group_size, bits=4)


def to_numpy(array) -> np.ndarray:
    if array.dtype == MX.uint32:
        return np.array(array)
    return np.array(array.astype(MX.float32))


def from_numpy(values: np.ndarray, dtype):
    """A spec's float32 inputs (exact in ``dtype``) as an mx array of ``dtype``; uint32 stays."""
    array = MX.array(values)
    return array if values.dtype == np.uint32 else array.astype(dtype)
