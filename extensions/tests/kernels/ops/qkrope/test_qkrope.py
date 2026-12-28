"""qkrope's correctness (§6.12 level 1): every implementation x dtype x case against the
reference, and the Metal one bit-identical to MLX's stock ``rms_norm`` and ``rope``."""

from __future__ import annotations

import numpy as np
import pytest
from omnia_ext.kernels.ops.qkrope.reference import RopeReference
from omnia_ext.kernels.ops.qkrope.spec import RopeSpec
from omnia_ext.kernels.registry import OpRegistry

from tests.kernels.arrays import MX, from_numpy, needs_metal, to_numpy

SPEC = RopeSpec()


def _check(case, inputs, got):
    want = RopeReference.apply(inputs.q, inputs.k, inputs.q_weight, inputs.k_weight,
                               case.offset, case.eps, case.base, case.scale, case.d)
    rtol, atol = SPEC.tolerance(case.dtype)
    for ours, theirs in zip(got, want, strict=True):
        np.testing.assert_allclose(np.asarray(ours, dtype=np.float64), theirs, rtol=rtol,
                                   atol=atol)


def test_the_registry_declares_a_metal_and_a_cpu_implementation():
    assert {i.backend for i in OpRegistry.default().impls("qkrope")} == {"metal", "cpu"}


def test_the_reference_rotates_the_halves_of_a_head_together():
    head = np.array([[1.0, 0.0, 0.0, 0.0]])

    turned = RopeReference.rope(head, position=np.pi / 2, base=1.0)

    np.testing.assert_allclose(turned, [[0.0, 0.0, 1.0, 0.0]], atol=1e-12)


@pytest.mark.parametrize("case", SPEC.cases, ids=lambda case: case.id)
def test_cpu_matches_the_reference(case):
    from omnia_ext.kernels.ops.qkrope.cpu.kernel import CpuQkrope

    inputs = SPEC.inputs(case, seed=1)

    got = CpuQkrope()(inputs.q, inputs.k, inputs.q_weight, inputs.k_weight, case.offset,
                      eps=case.eps, base=case.base, scale=case.scale, d=case.d,
                      dtype=case.dtype)

    _check(case, inputs, got)


@needs_metal
@pytest.mark.parametrize("case", SPEC.cases, ids=lambda case: case.id)
def test_metal_matches_the_reference(case):
    from omnia_ext.kernels.ops.qkrope.metal.kernel import MetalQkrope

    inputs = SPEC.inputs(case, seed=1)
    dt = getattr(MX, case.dtype)

    got = MetalQkrope()(from_numpy(inputs.q, dt), from_numpy(inputs.k, dt),
                        from_numpy(inputs.q_weight, dt), from_numpy(inputs.k_weight, dt),
                        MX.array(case.offset, dtype=MX.int32), eps=case.eps, base=case.base,
                        scale=case.scale, d=case.d)

    _check(case, inputs, [to_numpy(out) for out in got])


@needs_metal
@pytest.mark.parametrize("dtype", ["bfloat16", "float16", "float32"])
@pytest.mark.parametrize("d, base", [(128, 5e6), (64, 10000.0)])
@pytest.mark.parametrize("offset", [0, 1, 513, 30000])
def test_metal_is_bit_identical_to_mlx_stock_ops(dtype, d, base, offset):
    from omnia_ext.kernels.ops.qkrope.metal.kernel import MetalQkrope

    dt = getattr(MX, dtype)
    q = (MX.random.normal((1, 1, 6 * d), key=MX.random.key(offset)) * 3).astype(dt)
    k = (MX.random.normal((1, 1, 2 * d), key=MX.random.key(offset + 1)) * 3).astype(dt)
    qw, kw = (MX.random.uniform(0.5, 1.5, (d,), key=MX.random.key(s)).astype(dt) for s in (2, 3))

    def stock(x, w, heads):
        normed = MX.fast.rms_norm(x.reshape(1, 1, heads, d), w, 1e-6).transpose(0, 2, 1, 3)
        return MX.fast.rope(normed, d, traditional=False, base=base, scale=1.0, offset=offset)

    oq, ok = MetalQkrope()(q, k, qw, kw, MX.array(offset, dtype=MX.int32), eps=1e-6,
                           base=base, scale=1.0, d=d)

    assert oq.shape == (1, 6, 1, d) and ok.shape == (1, 2, 1, d)
    assert MX.array_equal(oq, stock(q, qw, 6)).item()
    assert MX.array_equal(ok, stock(k, kw, 2)).item()


@needs_metal
def test_metal_warms_up_through_the_dispatcher():
    from omnia_ext.kernels.dispatch import DeviceInfo, Dispatcher

    dispatcher = Dispatcher(OpRegistry.default(), DeviceInfo("metal", "apple-m4"))

    kernel = dispatcher.kernel("qkrope", "bfloat16", (1, 32, 8, 128), {})

    assert type(kernel).__name__ == "MetalQkrope"
