"""Fakes shared by the mlx extension's tests.

    Kernel      a qmv4 kernel that records its calls and returns zeros
    Dispatcher  hands out one kernel for 4-bit layers, as qmv4's constraints do (or none)
    layer       a small 4-bit (or 8-bit) bf16 QuantizedLinear
    Model       a model with a 4-bit and an 8-bit layer under ``layers`` and one under
                ``layers.<n>.mlp`` (``mlp_layer``), and a plain Linear
    Checks      system checks answering a fixed report
    Names       a ServedName that records the names it is given
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn


class Kernel:
    def __init__(self) -> None:
        self.calls = []

    def __call__(self, x, w, scales, biases, *, group_size, bits):
        self.calls.append((x.shape, group_size, bits))
        return mx.zeros((*x.shape[:-1], w.shape[0]), dtype=x.dtype)


class Dispatcher:
    def __init__(self, kernel=None) -> None:
        self.kernel_obj = kernel
        self.asked = []

    def kernel(self, op, dtype, shape, params):
        self.asked.append((op, dtype, shape, params))
        return self.kernel_obj if params.get("bits") == 4 else None


def layer(bits=4, group_size=64, dims=(256, 128), bias=False):
    made = nn.QuantizedLinear(dims[0], dims[1], bias=bias, group_size=group_size, bits=bits)
    made.update({k: v.astype(mx.bfloat16) if k != "weight" else v
                 for k, v in made.parameters().items()})
    return made


class _Mlp(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate_proj = layer()


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = layer()
        self.mlp = _Mlp()


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = [_Block(), layer(bits=8)]
        self.head = nn.Linear(4, 4)


class Checks:
    def __init__(self, report) -> None:
        self.report = report

    def run(self):
        return self.report


class Names:
    def __init__(self) -> None:
        self.applied = []

    def apply(self, name):
        self.applied.append(name)
        return True
