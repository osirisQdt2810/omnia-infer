"""``Qmvadd4Binding``: qmvadd4 bound to a quantised linear; None where it cannot run; the real
kernel bit-identical to the stock projection and add."""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")

from omnia_ext.mlx.bindings.qmvadd4.binding import Qmvadd4Binding  # noqa: E402

from tests.mlx.fakes import OpDispatcher, layer  # noqa: E402
from tests.mlx.metal_device import EXACT, real_dispatcher  # noqa: E402


def test_it_asks_for_the_layer_s_shape_and_passes_its_arrays():
    calls = []
    inner = layer(dims=(512, 256))
    dispatcher = OpDispatcher({"qmvadd4": lambda *a, **k: calls.append((a, k)) or "y"})

    binding = Qmvadd4Binding.build(inner, dispatcher)

    assert dispatcher.asked == [("qmvadd4", "bfloat16", (1, 256, 512),
                                 {"bits": 4, "group_size": 64})]
    assert binding("x", "r") == "y"
    args, kwargs = calls[0]
    assert args[0] == "x" and args[1] is inner["weight"] and args[4] == "r"
    assert kwargs == {"group_size": 64, "bits": 4}


def test_no_kernel_or_no_4_bit_layer_keeps_the_stock_path():
    assert Qmvadd4Binding.build(layer(), OpDispatcher({})) is None
    assert Qmvadd4Binding.build(layer(bits=8), OpDispatcher({"qmvadd4": object()})) is None


def _inputs():
    x = mx.random.normal((1, 1, 1024), key=mx.random.key(0)).astype(mx.bfloat16)
    return x, mx.random.normal((1, 1, 512), key=mx.random.key(1)).astype(mx.bfloat16)


def test_the_exact_kernel_is_bit_identical_to_the_stock_projection_and_add():
    inner = layer(dims=(1024, 512))
    binding = Qmvadd4Binding.build(inner, real_dispatcher(EXACT))
    x, r = _inputs()

    assert mx.array_equal(binding(x, r), r + inner(x)).item()


def test_the_default_kernel_agrees_with_the_stock_projection_and_add():
    inner = layer(dims=(1024, 512))
    binding = Qmvadd4Binding.build(inner, real_dispatcher())
    x, r = _inputs()

    assert mx.allclose(binding(x, r), r + inner(x), rtol=2e-2, atol=2e-2).item()
