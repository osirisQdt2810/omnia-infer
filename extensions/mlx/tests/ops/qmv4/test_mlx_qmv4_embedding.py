"""``ExtQuantizedEmbedding``: a tied lm_head's one row runs qmv4; lookups and several rows stay
stock; it keeps the embedding's parameters."""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from metal_device import real_dispatcher  # noqa: E402
from mlx_fakes import Dispatcher, Kernel  # noqa: E402
from omnia_ext_mlx.ops.qmv4.embedding import ExtQuantizedEmbedding  # noqa: E402


def _embedding(vocab=512, dims=256):
    made = nn.QuantizedEmbedding(vocab, dims, group_size=64, bits=4)
    made.update({k: v.astype(mx.bfloat16) if k != "weight" else v
                 for k, v in made.parameters().items()})
    return made


def test_one_row_runs_the_kernel_and_lookups_stay_stock():
    kernel = Kernel()
    dispatcher = Dispatcher(kernel)
    inner = _embedding()

    swapped = ExtQuantizedEmbedding.wrap(inner, dispatcher)
    swapped.as_linear(mx.ones((1, 1, 256), dtype=mx.bfloat16))
    many = swapped.as_linear(mx.ones((1, 3, 256), dtype=mx.bfloat16))
    looked = swapped(mx.array([[1, 2]]))

    assert dispatcher.asked == [("qmv4", "bfloat16", (1, 512, 256),
                                 {"bits": 4, "group_size": 64})]
    assert kernel.calls == [((1, 1, 256), 64, 4)]
    assert many.shape == (1, 3, 512)
    assert mx.array_equal(looked, inner(mx.array([[1, 2]]))).item()
    assert sorted(swapped.parameters()) == sorted(inner.parameters())


def test_no_kernel_or_another_module_keeps_the_stock_embedding():
    assert ExtQuantizedEmbedding.wrap(_embedding(), Dispatcher(None)) is None
    assert ExtQuantizedEmbedding.wrap(nn.Embedding(4, 4), Dispatcher(Kernel())) is None


def test_the_real_kernel_agrees_with_the_stock_lm_head():
    inner = _embedding(vocab=2048, dims=512)
    swapped = ExtQuantizedEmbedding.wrap(inner, real_dispatcher())
    x = mx.random.normal((1, 1, 512), key=mx.random.key(0)).astype(mx.bfloat16)

    assert mx.allclose(swapped.as_linear(x), inner.as_linear(x), rtol=2e-2, atol=5e-2).item()
