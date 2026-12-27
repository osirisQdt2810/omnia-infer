"""qmv4's correctness (§6.12 level 1): every implementation x dtype x case of the spec against
the reference, strided inputs, the reference against MLX's own layout, and the spec's
arithmetic. Metal cases skip where MLX or a Metal device is absent (CI prints which ran)."""

from __future__ import annotations

import numpy as np
import pytest
from omnia_ext.kernels.ops.qmv4.reference import QmvReference
from omnia_ext.kernels.ops.qmv4.spec import QmvCase, QmvSpec
from omnia_ext.kernels.registry import OpRegistry

SPEC = QmvSpec()
REGISTRY = OpRegistry.default()


def _metal():
    try:
        import mlx.core as mx
    except ImportError:
        return None
    return mx if mx.metal.is_available() else None


MX = _metal()
needs_metal = pytest.mark.skipif(MX is None, reason="no MLX with a Metal device here")


def _check(case: QmvCase, got: np.ndarray, inputs) -> None:
    want = QmvReference.matvec(inputs.x, inputs.w, inputs.scales, inputs.biases,
                               case.group_size)
    rtol, atol = SPEC.tolerance(case.dtype)
    np.testing.assert_allclose(np.asarray(got, dtype=np.float64), want, rtol=rtol, atol=atol)


def _run_metal(case: QmvCase, inputs, x=None):
    from omnia_ext.kernels.ops.qmv4.metal.kernel import MetalQmv4

    dtype = getattr(MX, case.dtype)
    kernel = MetalQmv4()
    xs = MX.array(inputs.x if x is None else x).astype(dtype)
    out = kernel(xs, MX.array(inputs.w), MX.array(inputs.scales).astype(dtype),
                 MX.array(inputs.biases).astype(dtype), group_size=case.group_size)
    return np.array(out.astype(MX.float32))


class TestTheSpec:
    def test_the_cases_are_qwen3_4b_decode_shapes_in_both_dtypes(self):
        shapes = {(case.n, case.k) for case in SPEC.cases}

        assert shapes == {(4096, 2560), (1024, 2560), (2560, 4096), (9728, 2560),
                          (2560, 9728), (151936, 2560)}
        assert {case.dtype for case in SPEC.cases} == {"bfloat16", "float16"}
        assert {case.group_size for case in SPEC.cases} == {64}

    def test_bytes_moved_counts_weights_scales_biases_activations_and_output(self):
        case = QmvCase("t", n=8, k=128, group_size=64, dtype="bfloat16")

        # 8 x 128 nibbles = 512 bytes; 8 x 2 groups x (scale + bias) x 2 bytes = 64;
        # 128 activations and 8 outputs x 2 bytes = 272.
        assert SPEC.bytes_moved(case) == 512 + 64 + 272
        assert SPEC.flops(case) == 2 * 8 * 128

    def test_inputs_are_exact_in_their_dtype_and_seeded(self):
        case = QmvCase("t", n=8, k=128, group_size=64, dtype="bfloat16")
        one, two = SPEC.inputs(case, seed=3), SPEC.inputs(case, seed=3)

        assert np.array_equal(one.w, two.w) and np.array_equal(one.x, two.x)
        assert np.all(one.x.view(np.uint32) & 0xFFFF == 0)
        assert one.w.shape == (8, 16) and one.scales.shape == (8, 2)

    def test_bf16_rounding_is_to_nearest_even(self):
        values = np.array([1.0, 1.0 + 2**-8, 1.0 + 3 * 2**-8], dtype=np.float32)

        assert QmvSpec.rounded(values, "bfloat16").tolist() == [1.0, 1.0, 1.0 + 2**-6]


class TestTheReference:
    def test_pack_and_unpack_are_inverse(self):
        q = np.random.default_rng(0).integers(0, 16, size=(3, 64), dtype=np.uint8)

        assert np.array_equal(QmvReference.unpack(QmvReference.pack(q)), q)

    def test_the_first_value_sits_in_the_lowest_bits(self):
        q = np.zeros((1, 8), dtype=np.uint8)
        q[0, 0], q[0, 7] = 0x3, 0xA

        assert QmvReference.pack(q)[0, 0] == 0xA0000003

    def test_matvec_is_scale_times_q_plus_bias(self):
        q = np.full((2, 64), 2, dtype=np.uint8)
        x = np.ones((1, 64))
        scales, biases = np.array([[0.5], [1.0]]), np.array([[-1.0], [0.25]])

        out = QmvReference.matvec(x, QmvReference.pack(q), scales, biases, 64)

        assert out.tolist() == [[0.0, 64 * 2.25]]

    @needs_metal
    def test_the_layout_is_mlx_own(self):
        weights = MX.random.normal((64, 256), key=MX.random.key(0)).astype(MX.float32)
        w, scales, biases = MX.quantize(weights, group_size=64, bits=4)

        ours = QmvReference.dequantize(np.array(w), np.array(scales), np.array(biases), 64)
        theirs = np.array(MX.dequantize(w, scales, biases, group_size=64, bits=4))

        np.testing.assert_allclose(ours, theirs, rtol=1e-6, atol=1e-6)


class TestEveryImplementation:
    def test_the_registry_declares_a_metal_and_a_cpu_implementation(self):
        assert {impl.backend for impl in REGISTRY.impls("qmv4")} == {"metal", "cpu"}

    @pytest.mark.parametrize("case", SPEC.cases, ids=lambda case: case.id)
    def test_cpu_matches_the_reference(self, case):
        from omnia_ext.kernels.ops.qmv4.cpu.kernel import CpuQmv4

        inputs = SPEC.inputs(case, seed=1)

        got = CpuQmv4()(inputs.x, inputs.w, inputs.scales, inputs.biases,
                        group_size=case.group_size, dtype=case.dtype)

        _check(case, got, inputs)

    @needs_metal
    @pytest.mark.parametrize("case", SPEC.cases, ids=lambda case: case.id)
    def test_metal_matches_the_reference(self, case):
        inputs = SPEC.inputs(case, seed=1)

        _check(case, _run_metal(case, inputs), inputs)

    @needs_metal
    @pytest.mark.parametrize("group_size", [32, 128])
    @pytest.mark.parametrize("n, k", [(64, 512), (64, 4096)], ids=["small", "large"])
    def test_metal_takes_every_declared_group_size_in_both_sizings(self, group_size, n, k):
        case = QmvCase("t", n=n, k=k, group_size=group_size, dtype="float32")
        inputs = SPEC.inputs(case, seed=2)

        _check(case, _run_metal(case, inputs), inputs)

    @needs_metal
    def test_metal_accepts_strided_activations(self):
        case = QmvCase("t", n=1024, k=2560, group_size=64, dtype="bfloat16")
        inputs = SPEC.inputs(case, seed=4)
        wide = MX.zeros((1, 2 * case.k), dtype=MX.bfloat16)
        wide[:, ::2] = MX.array(inputs.x).astype(MX.bfloat16)

        got = _run_metal(case, inputs, x=np.array(wide[:, ::2].astype(MX.float32)))

        _check(case, got, inputs)

    @needs_metal
    def test_metal_is_deterministic(self):
        case = QmvCase("t", n=1024, k=2560, group_size=64, dtype="bfloat16")
        inputs = SPEC.inputs(case, seed=5)

        assert np.array_equal(_run_metal(case, inputs), _run_metal(case, inputs))

    @needs_metal
    def test_metal_reads_what_mlx_quantize_writes(self):
        from omnia_ext.kernels.ops.qmv4.metal.kernel import MetalQmv4

        weights = MX.random.normal((1024, 2560), key=MX.random.key(1)) * 0.02
        w, scales, biases = MX.quantize(weights.astype(MX.bfloat16), group_size=64, bits=4)
        x = MX.random.normal((1, 1, 2560), key=MX.random.key(2)).astype(MX.bfloat16)

        ours = MetalQmv4()(x, w, scales, biases, group_size=64)
        stock = MX.quantized_matmul(x, w, scales, biases, transpose=True, group_size=64, bits=4)
        want = QmvReference.matvec(np.array(x.astype(MX.float32)).reshape(1, -1), np.array(w),
                                   np.array(scales.astype(MX.float32)),
                                   np.array(biases.astype(MX.float32)), 64)

        assert ours.shape == stock.shape == (1, 1, 1024)
        np.testing.assert_allclose(np.array(ours.astype(MX.float32)).reshape(1, -1), want,
                                   rtol=2e-2, atol=1e-2)
        # MLX's own kernel rounds more on the way (bf16 partial sums): agreement, not equality.
        np.testing.assert_allclose(np.array(ours.astype(MX.float32)),
                                   np.array(stock.astype(MX.float32)), rtol=2e-2, atol=5e-2)
