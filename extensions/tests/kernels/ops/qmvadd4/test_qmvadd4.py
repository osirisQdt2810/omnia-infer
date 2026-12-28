"""qmvadd4's correctness (§6.12 level 1): every implementation x dtype x case against the
reference, and the Metal one bit-identical to MLX's stock ``quantized_matmul`` then ``add``."""

from __future__ import annotations

import numpy as np
import pytest
from omnia_ext.kernels.ops.qmvadd4.reference import QmvaddReference
from omnia_ext.kernels.ops.qmvadd4.spec import QmvaddSpec
from omnia_ext.kernels.registry import OpRegistry

from tests.kernels.arrays import MX, from_numpy, needs_metal, quantised, to_numpy


def _impls():
    if MX is None:
        return []
    from omnia_ext.kernels.ops.qmvadd4.metal.exact import MetalExactQmvadd4
    from omnia_ext.kernels.ops.qmvadd4.metal.splitk import MetalQmvadd4

    return [MetalQmvadd4, MetalExactQmvadd4]


IMPLS = _impls()
SPEC = QmvaddSpec()


def _check(case, inputs, got):
    p = inputs.product
    want = QmvaddReference.apply(p.x, p.w, p.scales, p.biases, inputs.residual,
                                 case.group_size)
    rtol, atol = SPEC.tolerance(case.dtype)
    np.testing.assert_allclose(np.asarray(got, dtype=np.float64), want, rtol=rtol, atol=atol)


def test_the_registry_declares_a_metal_and_a_cpu_implementation():
    assert {i.backend for i in OpRegistry.default().impls("qmvadd4")} == {"metal", "cpu"}


def test_the_reference_adds_the_residual_to_the_product():
    from omnia_ext.kernels.ops.qmv4.reference import QmvReference

    q = np.full((2, 64), 2, dtype=np.uint8)
    out = QmvaddReference.apply(np.ones((1, 64)), QmvReference.pack(q), np.array([[0.5], [1.0]]),
                                np.array([[-1.0], [0.25]]), np.array([[1.0, -1.0]]), 64)

    assert out.tolist() == [[1.0, 64 * 2.25 - 1.0]]


@pytest.mark.parametrize("case", SPEC.cases, ids=lambda case: case.id)
def test_cpu_matches_the_reference(case):
    from omnia_ext.kernels.ops.qmvadd4.cpu.kernel import CpuQmvadd4

    inputs = SPEC.inputs(case, seed=1)
    p = inputs.product

    got = CpuQmvadd4()(p.x, p.w, p.scales, p.biases, inputs.residual,
                       group_size=case.group_size, dtype=case.dtype)

    _check(case, inputs, got)


@needs_metal
@pytest.mark.parametrize("impl", IMPLS, ids=lambda impl: impl.__name__)
@pytest.mark.parametrize("case", SPEC.cases, ids=lambda case: case.id)
def test_metal_matches_the_reference(case, impl):

    inputs = SPEC.inputs(case, seed=1)
    p, dt = inputs.product, getattr(MX, case.dtype)

    got = impl()(from_numpy(p.x, dt), MX.array(p.w), from_numpy(p.scales, dt),
                         from_numpy(p.biases, dt), from_numpy(inputs.residual, dt),
                         group_size=case.group_size)

    _check(case, inputs, to_numpy(got))


@needs_metal
@pytest.mark.parametrize("dtype", ["bfloat16", "float16", "float32"])
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_the_exact_kernel_is_bit_identical_to_mlx_stock_ops(dtype, group_size):
    from omnia_ext.kernels.ops.qmvadd4.metal.exact import MetalExactQmvadd4

    dt = getattr(MX, dtype)
    w, scales, biases = quantised(2560, 4096, dt, seed=3, group_size=group_size)
    x = MX.random.normal((1, 1, 4096), key=MX.random.key(4)).astype(dt)
    residual = (MX.random.normal((1, 1, 2560), key=MX.random.key(5)) * 4).astype(dt)
    kernel = MetalExactQmvadd4()

    stock = MX.quantized_matmul(x, w, scales, biases, transpose=True, group_size=group_size,
                                bits=4)
    ours = kernel(x, w, scales, biases, residual, group_size=group_size)
    alone = kernel.project(x, w, scales, biases, group_size=group_size)

    assert ours.shape == (1, 1, 2560)
    assert MX.array_equal(ours, residual + stock).item()
    assert MX.array_equal(alone, stock).item()


@needs_metal
def test_metal_warms_up_through_the_dispatcher():
    from omnia_ext.kernels.dispatch import DeviceInfo, Dispatcher

    dispatcher = Dispatcher(OpRegistry.default(), DeviceInfo("metal", "apple-m4"))

    kernel = dispatcher.kernel("qmvadd4", "bfloat16", (1, 2560, 9728),
                               {"bits": 4, "group_size": 64})

    assert type(kernel).__name__ == "MetalQmvadd4"


def test_the_metal_implementation_refuses_what_it_cannot_order_like_mlx():
    from omnia_ext.kernels.dispatch import DeviceInfo, Dispatcher

    dispatcher = Dispatcher(OpRegistry.default(), DeviceInfo("metal", "apple-m4"))

    chosen = dispatcher.select("qmvadd4", "bfloat16", (1, 2560, 2560 + 256),
                               {"bits": 4, "group_size": 64})

    assert chosen.impl is None and "multiple_of" in chosen.describe()
