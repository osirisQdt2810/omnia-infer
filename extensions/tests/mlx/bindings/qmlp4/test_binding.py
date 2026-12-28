"""``Qmlp4Binding``: qmlp4 bound to a norm and an MLP's three linears; None where it cannot run;
the real kernels bit-identical to the stock norm, MLP and residual."""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from omnia_ext.mlx.bindings.qmlp4.binding import Qmlp4Binding  # noqa: E402

from tests.mlx.fakes import OpDispatcher, layer  # noqa: E402
from tests.mlx.metal_device import EXACT, real_dispatcher  # noqa: E402


def _norm(dims=512):
    norm = nn.RMSNorm(dims, eps=1e-6)
    norm.weight = (1 + 0.1 * mx.random.normal((dims,), key=mx.random.key(9))).astype(
        mx.bfloat16)
    return norm


def _mlp():
    return layer(dims=(512, 1024)), layer(dims=(512, 1024)), layer(dims=(1024, 512))


def test_it_asks_for_the_intermediate_and_hidden_sizes():
    dispatcher = OpDispatcher({"qmlp4": object()})

    Qmlp4Binding.build(_norm(), *_mlp(), dispatcher)

    assert dispatcher.asked == [("qmlp4", "bfloat16", (1, 1024, 512),
                                 {"bits": 4, "group_size": 64})]


def test_shapes_that_do_not_chain_keep_the_stock_path():
    gate, up, _down = _mlp()

    assert Qmlp4Binding.build(_norm(), gate, up, layer(dims=(1024, 256)),
                              OpDispatcher({"qmlp4": object()})) is None
    assert Qmlp4Binding.build(_norm(), gate, layer(dims=(512, 512)), _down,
                              OpDispatcher({"qmlp4": object()})) is None


@pytest.mark.parametrize("override, exact", [(EXACT, True), (None, False)],
                         ids=["exact", "default"])
def test_the_real_kernels_match_the_stock_block(override, exact):
    norm, (gate, up, down) = _norm(), _mlp()
    binding = Qmlp4Binding.build(norm, gate, up, down, real_dispatcher(override))
    h = (mx.random.normal((1, 1, 512), key=mx.random.key(0)) * 3).astype(mx.bfloat16)

    normed = norm(h)
    stock = h + down(nn.silu(gate(normed)) * up(normed))

    if exact:
        assert mx.array_equal(binding(h), stock).item()
    else:
        assert mx.allclose(binding(h), stock, rtol=3e-2, atol=5e-2).item()
