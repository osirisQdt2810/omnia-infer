"""``Qwen3FusedDecode``, the optimisation ``qwen3.fused_decode``: every decoder layer becomes a
``FusedDecoderBlock``; prompts keep mlx-lm's path; with the exact
kernels a small Qwen3's greedy decode and its logits are bit-identical to stock, with the
default ones its logits agree to bf16 rounding."""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from omnia_ext.mlx.base import discovered  # noqa: E402
from omnia_ext.mlx.models.qwen3.block import FusedDecoderBlock  # noqa: E402
from omnia_ext.mlx.models.qwen3.decode import Qwen3FusedDecode  # noqa: E402

from tests.mlx.fakes import Model, OpDispatcher, qwen3_model  # noqa: E402
from tests.mlx.metal_device import EXACT, real_dispatcher  # noqa: E402


class _Recorder:
    """A fused op that records its calls and answers with the shapes the block expects."""

    def __init__(self, shapes):
        self.shapes, self.calls = shapes, 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        made = [mx.zeros(shape, dtype=mx.bfloat16) for shape in self.shapes]
        return made[0] if len(made) == 1 else tuple(made)


def _recorders():
    return {"qkv4": _Recorder([(1, 1, 512), (1, 1, 256), (1, 1, 256)]),
            "qkrope": _Recorder([(1, 4, 1, 128), (1, 2, 1, 128)]),
            "qmvadd4": _Recorder([(1, 1, 512)]), "qmlp4": _Recorder([(1, 1, 512)])}


def test_it_registers_itself_with_the_four_fused_ops():
    found = discovered().resolve(Qwen3FusedDecode.ops, {"qwen3.fused_decode": {}})

    assert [type(extension) for extension in found] == [Qwen3FusedDecode]


def test_every_decoder_layer_is_swapped_keeping_the_parameters():
    from mlx.utils import tree_flatten

    model = qwen3_model()
    before = dict(tree_flatten(model.parameters()))

    assert Qwen3FusedDecode().swap(model, OpDispatcher(_recorders())) == 2
    assert all(isinstance(block, FusedDecoderBlock) for block in model.layers)
    after = dict(tree_flatten(model.parameters()))
    assert sorted(after) == sorted(before)
    assert all(after[name] is before[name] for name in before)


def test_nothing_to_fuse_keeps_every_layer_and_other_models_alone():
    assert Qwen3FusedDecode().swap(qwen3_model(), OpDispatcher({})) == 0
    assert Qwen3FusedDecode().swap(Model(), OpDispatcher(_recorders())) == 0


def test_a_decode_row_runs_the_fused_ops_and_a_prompt_the_stock_layer():
    from mlx_lm.models.cache import make_prompt_cache

    model = qwen3_model(layers=1)
    kernels = _recorders()
    Qwen3FusedDecode().swap(model, OpDispatcher(kernels))
    cache = make_prompt_cache(model)

    mx.eval(model(mx.array([[1, 2, 3]]), cache=cache))
    assert all(k.calls == 0 for k in kernels.values())
    mx.eval(model(mx.array([[4]]), cache=cache))
    assert [k.calls for k in kernels.values()] == [1, 1, 1, 1]
    assert cache[0].offset == 4


def test_a_part_without_a_kernel_runs_stock():
    from mlx_lm.models.cache import make_prompt_cache

    model = qwen3_model(layers=1)
    kernels = _recorders()
    del kernels["qkrope"]
    Qwen3FusedDecode().swap(model, OpDispatcher(kernels))
    cache = make_prompt_cache(model)

    mx.eval(model(mx.array([[1, 2]]), cache=cache))
    mx.eval(model(mx.array([[3]]), cache=cache))

    assert kernels["qkv4"].calls == 1 and kernels["qmlp4"].calls == 1


def _greedy(model, steps=24):
    from mlx_lm.models.cache import make_prompt_cache

    cache = make_prompt_cache(model)
    logits = model(mx.array([[5, 17, 42, 99, 3]]), cache=cache)[:, -1]
    tokens, rows = [], []
    for _ in range(steps):
        token = mx.argmax(logits, axis=-1)
        tokens.append(token.item())
        logits = model(token[None], cache=cache)[:, -1]
        rows.append(logits)
    return tokens, mx.concatenate(rows)


def test_the_exact_kernels_decode_bit_identically_to_stock():
    stock, fused = qwen3_model(seed=3), qwen3_model(seed=3)
    assert Qwen3FusedDecode().swap(fused, real_dispatcher(EXACT)) == 2

    stock_tokens, stock_logits = _greedy(stock)
    fused_tokens, fused_logits = _greedy(fused)

    assert fused_tokens == stock_tokens
    assert mx.array_equal(fused_logits, stock_logits).item()


def test_the_default_kernels_agree_with_stock_teacher_forced():
    from mlx_lm.models.cache import make_prompt_cache

    stock, fused = qwen3_model(seed=3), qwen3_model(seed=3)
    assert Qwen3FusedDecode().swap(fused, real_dispatcher()) == 2
    tokens, stock_logits = _greedy(stock)

    cache = make_prompt_cache(fused)
    fused(mx.array([[5, 17, 42, 99, 3]]), cache=cache)
    rows = [fused(mx.array([[token]]), cache=cache)[:, -1] for token in tokens]

    assert mx.allclose(mx.concatenate(rows), stock_logits, rtol=5e-2, atol=5e-2).item()


def test_exact_picks_the_bit_identical_implementations():
    chosen = Qwen3FusedDecode().override({"qwen3.fused_decode": {"exact": True}})

    assert chosen == EXACT
    assert Qwen3FusedDecode().override({"qwen3.fused_decode": {"exact": "yes"}}) == {}


def test_a_batch_of_one_decodes_like_stock_through_mlx_lm_s_batch_cache():
    """mlx-lm's server batches even a single stream (BatchKVCache: an array offset, a mask)."""
    from mlx_lm.models.cache import BatchKVCache

    stock, fused = qwen3_model(seed=4), qwen3_model(seed=4)
    assert Qwen3FusedDecode().swap(fused, real_dispatcher(EXACT)) == 2

    def run(model):
        cache = [BatchKVCache([0]) for _ in model.layers]
        logits = model(mx.array([[5, 17, 42, 99, 3]]), cache=cache)[:, -1]
        rows = []
        for _ in range(8):
            logits = model(mx.argmax(logits, axis=-1)[:, None], cache=cache)[:, -1]
            rows.append(logits)
        return mx.concatenate(rows)

    assert mx.array_equal(run(fused), run(stock)).item()
