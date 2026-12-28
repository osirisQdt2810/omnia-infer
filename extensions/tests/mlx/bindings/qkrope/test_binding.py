"""``QkropeBinding``: qkrope bound to an attention's q/k norms and RoPE; None where it cannot
run; one position array per step; the real kernel bit-identical to the stock norms and RoPE."""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from omnia_ext.mlx.bindings.qkrope.binding import QkropeBinding  # noqa: E402

from tests.mlx.fakes import OpDispatcher  # noqa: E402
from tests.mlx.metal_device import real_dispatcher  # noqa: E402


def _norms():
    made = []
    for seed in (1, 2):
        norm = nn.RMSNorm(128, eps=1e-6)
        norm.weight = (1 + 0.1 * mx.random.normal((128,), key=mx.random.key(seed))).astype(
            mx.bfloat16)
        made.append(norm)
    return made


def test_it_asks_for_the_heads_and_head_dim():
    dispatcher = OpDispatcher({"qkrope": object()})

    QkropeBinding.build(*_norms(), nn.RoPE(128, base=5e6), 4, 2, 128, dispatcher)

    assert dispatcher.asked == [("qkrope", "bfloat16", (1, 4, 2, 128), {})]


@pytest.mark.parametrize("rope", [nn.RoPE(128, traditional=True), nn.RoPE(64)],
                         ids=["traditional", "partial"])
def test_a_rope_it_does_not_reproduce_keeps_the_stock_path(rope):
    assert QkropeBinding.build(*_norms(), rope, 4, 2, 128,
                               OpDispatcher({"qkrope": object()})) is None


def test_one_position_array_serves_every_layer_of_a_step():
    first = QkropeBinding.position(41)

    assert QkropeBinding.position(41) is first
    assert QkropeBinding.position(42).item() == 42


@pytest.mark.parametrize("offset", [0, 17, 3000])
def test_the_real_kernel_is_bit_identical_to_the_stock_norms_and_rope(offset):
    q_norm, k_norm = _norms()
    rope = nn.RoPE(128, base=5e6)
    binding = QkropeBinding.build(q_norm, k_norm, rope, 4, 2, 128, real_dispatcher())
    q = (mx.random.normal((1, 1, 512), key=mx.random.key(3)) * 3).astype(mx.bfloat16)
    k = (mx.random.normal((1, 1, 256), key=mx.random.key(4)) * 3).astype(mx.bfloat16)

    oq, ok = binding(q, k, offset)

    sq = rope(q_norm(q.reshape(1, 1, 4, 128)).transpose(0, 2, 1, 3), offset=offset)
    sk = rope(k_norm(k.reshape(1, 1, 2, 128)).transpose(0, 2, 1, 3), offset=offset)
    assert mx.array_equal(oq, sq).item() and mx.array_equal(ok, sk).item()


def test_a_batch_cache_s_one_element_offset_becomes_a_scalar():
    position = QkropeBinding.position(mx.array([7], dtype=mx.int32))

    assert position.shape == () and position.item() == 7
