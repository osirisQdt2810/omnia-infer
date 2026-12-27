"""``QuantisedLinear``: an affine 4-bit quantised linear's arrays and quantisation, or None."""

from __future__ import annotations

import pytest

pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from omnia_ext.mlx.bindings.quantised import QuantisedLinear  # noqa: E402

from tests.mlx.fakes import layer  # noqa: E402


def test_it_reads_the_layer_s_own_arrays_and_quantisation():
    inner = layer(dims=(256, 128))

    view = QuantisedLinear.of(inner)

    assert view.arrays[0] is inner["weight"] and view.arrays[2] is inner["biases"]
    assert (view.n, view.k, view.group_size, view.bits, view.dtype) == (
        128, 256, 64, 4, "bfloat16")
    assert view.params == {"bits": 4, "group_size": 64}


@pytest.mark.parametrize("module", [layer(bits=8), layer(bias=True), nn.Linear(4, 4)],
                         ids=["8-bit", "additive bias", "not quantised"])
def test_what_the_fused_ops_cannot_run_has_no_view(module):
    assert QuantisedLinear.of(module) is None


def test_matches_compares_input_width_quantisation_and_dtype():
    one = QuantisedLinear.of(layer(dims=(256, 128)))

    assert one.matches(QuantisedLinear.of(layer(dims=(256, 64))))
    assert not one.matches(QuantisedLinear.of(layer(dims=(512, 128))))
    assert not one.matches(QuantisedLinear.of(layer(dims=(256, 128), group_size=32)))
