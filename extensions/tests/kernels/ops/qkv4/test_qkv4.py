"""qkv4's correctness (§6.12 level 1): every implementation x dtype x case against the
reference, and the Metal one bit-identical to MLX's stock norm and three projections."""

from __future__ import annotations

import numpy as np
import pytest
from omnia_ext.kernels.ops.qkv4.reference import QkvReference
from omnia_ext.kernels.ops.qkv4.spec import QkvSpec
from omnia_ext.kernels.registry import OpRegistry

from tests.kernels.arrays import MX, from_numpy, needs_metal, quantised, to_numpy


def _impls():
    if MX is None:
        return []
    from omnia_ext.kernels.ops.qkv4.metal.exact import MetalExactQkv4
    from omnia_ext.kernels.ops.qkv4.metal.splitk import MetalQkv4

    return [MetalQkv4, MetalExactQkv4]


IMPLS = _impls()
SPEC = QkvSpec()


def _check(case, inputs, got):
    want = QkvReference.apply(inputs.x, inputs.norm_weight, inputs.projections, case.eps,
                              case.group_size)
    rtol, atol = SPEC.tolerance(case.dtype)
    for ours, theirs in zip(got, want, strict=True):
        np.testing.assert_allclose(np.asarray(ours, dtype=np.float64), theirs, rtol=rtol,
                                   atol=atol)


def test_the_registry_declares_a_metal_and_a_cpu_implementation():
    assert {i.backend for i in OpRegistry.default().impls("qkv4")} == {"metal", "cpu"}


@pytest.mark.parametrize("case", SPEC.cases, ids=lambda case: case.id)
def test_cpu_matches_the_reference(case):
    from omnia_ext.kernels.ops.qkv4.cpu.kernel import CpuQkv4

    inputs = SPEC.inputs(case, seed=1)

    got = CpuQkv4()(inputs.x, inputs.norm_weight, *inputs.projections, eps=case.eps,
                    group_size=case.group_size, dtype=case.dtype)

    _check(case, inputs, got)


@needs_metal
@pytest.mark.parametrize("impl", IMPLS, ids=lambda impl: impl.__name__)
@pytest.mark.parametrize("case", SPEC.cases, ids=lambda case: case.id)
def test_metal_matches_the_reference(case, impl):

    inputs = SPEC.inputs(case, seed=1)
    dt = getattr(MX, case.dtype)
    projections = [tuple(from_numpy(a, dt) for a in p) for p in inputs.projections]

    got = impl()(from_numpy(inputs.x, dt), from_numpy(inputs.norm_weight, dt),
                      *projections, eps=case.eps, group_size=case.group_size)

    _check(case, inputs, [to_numpy(out) for out in got])


@needs_metal
@pytest.mark.parametrize("dtype", ["bfloat16", "float16", "float32"])
@pytest.mark.parametrize("k", [2560, 4096])
def test_the_exact_kernel_is_bit_identical_to_mlx_stock_ops(dtype, k):
    from omnia_ext.kernels.ops.qkv4.metal.exact import MetalExactQkv4

    dt = getattr(MX, dtype)
    q, kk, v = (quantised(n, k, dt, seed=s) for s, n in ((1, 2048), (2, 512), (3, 512)))
    weight = MX.random.uniform(0.5, 1.5, (k,), key=MX.random.key(4)).astype(dt)
    x = (MX.random.normal((1, 1, k), key=MX.random.key(5)) * 3).astype(dt)
    normed = MX.fast.rms_norm(x, weight, 1e-6)

    ours = MetalExactQkv4()(x, weight, q, kk, v, eps=1e-6, group_size=64)

    for got, m in zip(ours, (q, kk, v), strict=True):
        stock = MX.quantized_matmul(normed, *m, transpose=True, group_size=64, bits=4)
        assert got.shape == stock.shape
        assert MX.array_equal(got, stock).item()


@needs_metal
def test_metal_warms_up_through_the_dispatcher():
    from omnia_ext.kernels.dispatch import DeviceInfo, Dispatcher

    dispatcher = Dispatcher(OpRegistry.default(), DeviceInfo("metal", "apple-m4"))

    kernel = dispatcher.kernel("qkv4", "bfloat16", (1, 4096, 1024, 2560),
                               {"bits": 4, "group_size": 64})

    assert type(kernel).__name__ == "MetalQkv4"
