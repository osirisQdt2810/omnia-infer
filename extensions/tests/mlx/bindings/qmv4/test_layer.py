"""``ExtQuantizedLinear``: one decode row runs the kernel, anything else the stock path; it keeps
the layer's own parameters; a layer it cannot run stays stock."""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from omnia_ext.kernels.dispatch import Dispatcher as RealDispatcher  # noqa: E402
from omnia_ext.kernels.registry import OpRegistry  # noqa: E402
from omnia_ext.mlx.bindings.qmv4.layer import ExtQuantizedLinear  # noqa: E402
from omnia_ext.mlx.checks import SystemChecks  # noqa: E402

from tests.mlx.fakes import Dispatcher, Kernel, layer  # noqa: E402

METAL = mx.metal.is_available()


def test_one_row_runs_the_kernel_and_several_the_stock_path():
    kernel = Kernel()
    dispatcher = Dispatcher(kernel)
    inner = layer()

    swapped = ExtQuantizedLinear.wrap(inner, dispatcher)
    one = swapped(mx.ones((1, 1, 256), dtype=mx.bfloat16))
    many = swapped(mx.ones((1, 5, 256), dtype=mx.bfloat16))

    assert dispatcher.asked == [("qmv4", "bfloat16", (1, 128, 256),
                                 {"bits": 4, "group_size": 64})]
    assert kernel.calls == [((1, 1, 256), 64, 4)]
    assert one.shape == (1, 1, 128) and many.shape == (1, 5, 128)
    assert mx.allclose(many, inner(mx.ones((1, 5, 256), dtype=mx.bfloat16))).item()


def test_it_keeps_the_layer_s_own_parameters():
    inner = layer(bias=True)

    swapped = ExtQuantizedLinear.wrap(inner, Dispatcher(Kernel()))

    assert sorted(swapped.parameters()) == sorted(inner.parameters()) == [
        "bias", "biases", "scales", "weight"]
    assert swapped["weight"] is inner["weight"]
    assert isinstance(swapped, nn.QuantizedLinear)


def test_the_bias_is_added_after_the_kernel():
    inner = layer(bias=True)
    inner.bias = mx.full((128,), 2.0, dtype=mx.bfloat16)

    out = ExtQuantizedLinear.wrap(inner, Dispatcher(Kernel()))(
        mx.ones((1, 256), dtype=mx.bfloat16))

    assert mx.all(out == 2).item()


def test_a_one_dimensional_row_runs_the_kernel():
    kernel = Kernel()

    ExtQuantizedLinear.wrap(layer(), Dispatcher(kernel))(mx.ones((256,), dtype=mx.bfloat16))

    assert kernel.calls == [((256,), 64, 4)]


def test_activations_of_another_dtype_take_the_stock_path():
    kernel = Kernel()

    ExtQuantizedLinear.wrap(layer(), Dispatcher(kernel))(mx.ones((1, 256)))

    assert kernel.calls == []


def test_no_kernel_keeps_the_stock_layer():
    assert ExtQuantizedLinear.wrap(layer(bits=8), Dispatcher(None)) is None


def test_only_affine_quantised_linears_are_wrapped():
    dispatcher = Dispatcher(Kernel())

    assert ExtQuantizedLinear.wrap(nn.Linear(4, 4), dispatcher) is None
    assert ExtQuantizedLinear.wrap(ExtQuantizedLinear.wrap(layer(), dispatcher),
                                   dispatcher) is None


@pytest.mark.skipif(not METAL, reason="no Metal device here")
def test_the_real_kernel_agrees_with_the_stock_layer():
    inner = layer(dims=(2560, 1024))
    report = SystemChecks().run()
    if not report.ok or report.device.arch == "any":
        why = report.reason or "its architecture is unknown"
        pytest.skip(f"the declarations reject this device: {why}")
    dispatcher = RealDispatcher(OpRegistry.default(), report.device)

    swapped = ExtQuantizedLinear.wrap(inner, dispatcher)
    x = mx.random.normal((1, 1, 2560), key=mx.random.key(0)).astype(mx.bfloat16)

    assert swapped is not None
    assert mx.allclose(swapped(x), inner(x), rtol=2e-2, atol=5e-2).item()
