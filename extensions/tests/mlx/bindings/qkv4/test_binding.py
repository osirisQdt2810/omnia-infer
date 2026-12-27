"""``Qkv4Binding``: qkv4 bound to an input norm and q, k, v; None where it cannot run; the real
kernel bit-identical to the stock norm and projections."""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from omnia_ext.mlx.bindings.qkv4.binding import Qkv4Binding  # noqa: E402

from tests.mlx.fakes import OpDispatcher, layer  # noqa: E402
from tests.mlx.metal_device import EXACT, real_dispatcher  # noqa: E402


def _norm(dims=512):
    norm = nn.RMSNorm(dims, eps=1e-6)
    norm.weight = (1 + 0.1 * mx.random.normal((dims,), key=mx.random.key(9))).astype(
        mx.bfloat16)
    return norm


def test_it_asks_for_q_and_kv_rows_and_the_input_width():
    dispatcher = OpDispatcher({"qkv4": object()})

    Qkv4Binding.build(_norm(), layer(dims=(512, 512)), layer(dims=(512, 256)),
                      layer(dims=(512, 256)), dispatcher)

    assert dispatcher.asked == [("qkv4", "bfloat16", (1, 512, 256, 512),
                                 {"bits": 4, "group_size": 64})]


@pytest.mark.parametrize("parts", [
    (nn.LayerNorm(512), layer(dims=(512, 512)), layer(dims=(512, 256)), layer(dims=(512, 256))),
    (_norm(), layer(dims=(512, 512)), layer(dims=(512, 256)), layer(dims=(512, 128))),
    (_norm(), layer(dims=(512, 512)), layer(dims=(512, 256), group_size=32),
     layer(dims=(512, 256))),
    (_norm(), layer(dims=(512, 512), bits=8), layer(dims=(512, 256)), layer(dims=(512, 256))),
], ids=["another norm", "k and v differ", "quantisations differ", "8-bit"])
def test_what_one_launch_cannot_take_keeps_the_stock_path(parts):
    assert Qkv4Binding.build(*parts, OpDispatcher({"qkv4": object()})) is None


@pytest.mark.parametrize("override, exact", [(EXACT, True), (None, False)],
                         ids=["exact", "default"])
def test_the_real_kernel_matches_the_stock_norm_and_projections(override, exact):
    norm, q, k, v = _norm(), layer(dims=(512, 512)), layer(dims=(512, 256)), layer(
        dims=(512, 256))
    binding = Qkv4Binding.build(norm, q, k, v, real_dispatcher(override))
    x = (mx.random.normal((1, 1, 512), key=mx.random.key(0)) * 3).astype(mx.bfloat16)

    got = binding(x)

    normed = norm(x)
    for ours, proj in zip(got, (q, k, v), strict=True):
        if exact:
            assert mx.array_equal(ours, proj(normed)).item()
        else:
            assert mx.allclose(ours, proj(normed), rtol=2e-2, atol=2e-2).item()
