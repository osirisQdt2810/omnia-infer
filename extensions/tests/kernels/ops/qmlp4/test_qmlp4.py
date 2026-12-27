"""qmlp4's correctness (§6.12 level 1): every implementation x dtype x case against the
reference, and the Metal one bit-identical to MLX's stock seven ops."""

from __future__ import annotations

import numpy as np
import pytest
from omnia_ext.kernels.ops.qmlp4.reference import MlpReference
from omnia_ext.kernels.ops.qmlp4.spec import MlpSpec
from omnia_ext.kernels.registry import OpRegistry

from tests.kernels.arrays import MX, from_numpy, needs_metal, quantised, to_numpy


def _impls():
    if MX is None:
        return []
    from omnia_ext.kernels.ops.qmlp4.metal.exact import MetalExactQmlp4
    from omnia_ext.kernels.ops.qmlp4.metal.splitk import MetalQmlp4

    return [MetalQmlp4, MetalExactQmlp4]


IMPLS = _impls()
SPEC = MlpSpec()


def _check(case, inputs, got):
    want = MlpReference.apply(inputs.h, inputs.norm_weight, inputs.gate, inputs.up,
                              inputs.down, case.eps, case.group_size)
    rtol, atol = SPEC.tolerance(case.dtype)
    np.testing.assert_allclose(np.asarray(got, dtype=np.float64), want, rtol=rtol, atol=atol)


def test_the_registry_declares_a_metal_and_a_cpu_implementation():
    assert {i.backend for i in OpRegistry.default().impls("qmlp4")} == {"metal", "cpu"}


def test_the_reference_norm_has_unit_root_mean_square():
    x = np.array([[3.0, -4.0, 0.0, 5.0]])

    n = MlpReference.rms_norm(x, np.ones(4), eps=0.0)

    assert np.isclose(np.sqrt(np.mean(n * n)), 1.0)
    assert MlpReference.silu(np.array([0.0]))[0] == 0.0


@pytest.mark.parametrize("case", SPEC.cases, ids=lambda case: case.id)
def test_cpu_matches_the_reference(case):
    from omnia_ext.kernels.ops.qmlp4.cpu.kernel import CpuQmlp4

    inputs = SPEC.inputs(case, seed=1)

    got = CpuQmlp4()(inputs.h, inputs.norm_weight, inputs.gate, inputs.up, inputs.down,
                     eps=case.eps, group_size=case.group_size, dtype=case.dtype)

    _check(case, inputs, got)


@needs_metal
@pytest.mark.parametrize("impl", IMPLS, ids=lambda impl: impl.__name__)
@pytest.mark.parametrize("case", SPEC.cases, ids=lambda case: case.id)
def test_metal_matches_the_reference(case, impl):

    inputs = SPEC.inputs(case, seed=1)
    dt = getattr(MX, case.dtype)

    def mx(matrix):
        return tuple(from_numpy(a, dt) for a in matrix)

    got = impl()(from_numpy(inputs.h, dt), from_numpy(inputs.norm_weight, dt),
                       mx(inputs.gate), mx(inputs.up), mx(inputs.down), eps=case.eps,
                       group_size=case.group_size)

    _check(case, inputs, to_numpy(got))


@needs_metal
@pytest.mark.parametrize("dtype", ["bfloat16", "float16", "float32"])
@pytest.mark.parametrize("k", [2560, 4096])
def test_the_exact_kernel_is_bit_identical_to_mlx_stock_ops(dtype, k):
    import mlx.nn as nn
    from omnia_ext.kernels.ops.qmlp4.metal.exact import MetalExactQmlp4

    dt, n = getattr(MX, dtype), 3072
    gate, up = quantised(n, k, dt, seed=1), quantised(n, k, dt, seed=2)
    down = quantised(k, n, dt, seed=3)
    weight = MX.random.uniform(0.5, 1.5, (k,), key=MX.random.key(4)).astype(dt)
    h = (MX.random.normal((1, 1, k), key=MX.random.key(5)) * 3).astype(dt)

    def proj(x, m):
        return MX.quantized_matmul(x, *m, transpose=True, group_size=64, bits=4)

    normed = MX.fast.rms_norm(h, weight, 1e-6)
    act = nn.silu(proj(normed, gate)) * proj(normed, up)
    stock = h + proj(act, down)
    kernel = MetalExactQmlp4()

    assert MX.array_equal(kernel.activation(h, weight, gate, up, eps=1e-6, group_size=64),
                          act).item()
    assert MX.array_equal(kernel(h, weight, gate, up, down, eps=1e-6, group_size=64),
                          stock).item()


@needs_metal
def test_metal_warms_up_through_the_dispatcher():
    from omnia_ext.kernels.dispatch import DeviceInfo, Dispatcher

    dispatcher = Dispatcher(OpRegistry.default(), DeviceInfo("metal", "apple-m4"))

    kernel = dispatcher.kernel("qmlp4", "bfloat16", (1, 9728, 2560),
                               {"bits": 4, "group_size": 64})

    assert type(kernel).__name__ == "MetalQmlp4"


def test_the_split_k_kernel_wins_and_the_exact_one_stops_at_mlx_single_row_norm():
    from omnia_ext.kernels.dispatch import DeviceInfo, Dispatcher

    dispatcher = Dispatcher(OpRegistry.default(), DeviceInfo("metal", "apple-m4"))
    params = {"bits": 4, "group_size": 64}

    usual = dispatcher.select("qmlp4", "bfloat16", (1, 9728, 2560), params)
    wide = dispatcher.select("qmlp4", "bfloat16", (1, 9728, 5120), params)

    assert usual.impl.name == "metal_v1"
    assert ("metal_exact", "lower priority than metal_v1") in usual.rejected
    assert wide.impl.name == "metal_v1" and "k=5120 breaks" in wide.describe()
