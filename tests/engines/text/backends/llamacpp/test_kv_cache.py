"""``KvCacheLayout``: what llama.cpp's KV cache takes for a window, from a model's own GGUF keys.
A global layer grows with the window; a sliding-window layer holds its window and one
micro-batch per slot; q8_0 and q4_0 store 32 values in 34 and 18 bytes."""

from __future__ import annotations

import io

import pytest

from omnia_infer.core.home import KV_CACHE_TYPES
from omnia_infer.engines.text.backends.llamacpp.gguf_header import GgufHeader
from omnia_infer.engines.text.backends.llamacpp.kv_cache import (
    BYTES_PER_ELEMENT,
    UBATCH,
    AttentionLayer,
    KvCacheLayout,
)
from tests.helpers import GEMMA4_GGUF, QWEN3_4B_GGUF, gguf_bytes

MIB = 1024 * 1024


def _layout(metadata: dict) -> KvCacheLayout:
    layout = KvCacheLayout.from_header(GgufHeader.parse(io.BytesIO(gguf_bytes(metadata))))
    assert layout is not None
    return layout


def test_every_cache_type_an_operator_may_name_has_a_size():
    assert set(BYTES_PER_ELEMENT) == set(KV_CACHE_TYPES)


class TestFullAttention:
    """Qwen3 4B: 36 layers x 8 KV heads x (128 + 128) x 2 bytes = 144 KiB a token."""

    def test_32k_takes_4608_mib_in_f16(self):
        assert _layout(QWEN3_4B_GGUF).bytes_for(32768) == 4608 * MIB

    def test_the_catalogs_8192_takes_1152_mib(self):
        assert _layout(QWEN3_4B_GGUF).bytes_for(8192) == 1152 * MIB

    def test_slots_share_the_window_without_growing_the_cache(self):
        layout = _layout(QWEN3_4B_GGUF)
        assert layout.bytes_for(32768, 4) == layout.bytes_for(32768, 1)

    def test_q8_0_takes_34_bytes_for_each_32_values(self):
        assert _layout(QWEN3_4B_GGUF).bytes_for(32768, cache_type="q8_0") == 4608 * MIB * 34 // 64

    def test_q4_0_takes_18(self):
        assert _layout(QWEN3_4B_GGUF).bytes_for(32768, cache_type="q4_0") == 4608 * MIB * 18 // 64

    def test_without_key_widths_the_embedding_over_the_heads_is_used(self):
        metadata = {k: v for k, v in QWEN3_4B_GGUF.items() if "_length" not in k
                    or k.endswith("context_length")}
        metadata.update({"qwen3.embedding_length": 4096, "qwen3.attention.head_count": 32})
        assert _layout(metadata).layers[0] == AttentionLayer(8, 128, 128)


class TestSlidingWindow:
    """Gemma 4 26B: 5 global layers x 2 KV heads x (512 + 512); 25 sliding over 1024 tokens,
    each 8 x (256 + 256)."""

    def test_the_layout_follows_the_per_layer_keys(self):
        layers = _layout(GEMMA4_GGUF).layers
        assert layers[5] == AttentionLayer(2, 512, 512)
        assert layers[0] == AttentionLayer(8, 256, 256, window=1024)
        assert sum(1 for layer in layers if not layer.window) == 5

    def test_128k_for_each_of_two_slots_takes_5720_mib_in_f16(self):
        global_part = 5 * 2 * 1024 * 2 * 262144
        swa_part = 25 * 8 * 512 * 2 * 2 * (1024 + UBATCH)
        assert global_part + swa_part == 5720 * MIB
        assert _layout(GEMMA4_GGUF).bytes_for(262144, 2) == 5720 * MIB

    def test_and_about_3039_mib_in_q8_0(self):
        assert _layout(GEMMA4_GGUF).bytes_for(262144, 2, cache_type="q8_0") == 5720 * MIB * 17 // 32

    def test_one_128k_slot_takes_half(self):
        assert _layout(GEMMA4_GGUF).bytes_for(131072, 1) == 2860 * MIB

    def test_a_window_below_the_slide_is_held_whole(self):
        layout = _layout(GEMMA4_GGUF)
        assert layout.bytes_for(1024, 2) == (5 * 2 * 1024 + 25 * 8 * 512) * 2 * 1024

    def test_a_unified_cache_holds_each_window_once_for_every_slot(self):
        unified = _layout(GEMMA4_GGUF).bytes_for(262144, 2, unified=True)
        assert unified == (5 * 2 * 1024 * 262144 + 25 * 8 * 512 * (2 * 1024 + UBATCH)) * 2

    def test_a_whole_number_pattern_makes_every_nth_layer_global(self):
        metadata = {**GEMMA4_GGUF, "gemma4.attention.sliding_window_pattern": 6,
                    "gemma4.attention.head_count_kv": 8}
        globals_ = [i for i, layer in enumerate(_layout(metadata).layers) if not layer.window]
        assert globals_ == [5, 11, 17, 23, 29]

    def test_a_window_with_no_pattern_counts_every_layer_whole(self):
        metadata = {k: v for k, v in GEMMA4_GGUF.items() if not k.endswith("window_pattern")}
        assert not any(layer.window for layer in _layout(metadata).layers)

    def test_layers_sharing_anothers_cache_hold_none(self):
        metadata = {**GEMMA4_GGUF, "gemma4.attention.shared_kv_layers": 10}
        assert [layer.kv_heads for layer in _layout(metadata).layers[20:]] == [0] * 10


@pytest.mark.parametrize("missing", ["qwen3.block_count", "qwen3.attention.head_count_kv"])
def test_a_header_without_the_attention_shape_has_no_layout(missing):
    metadata = {k: v for k, v in QWEN3_4B_GGUF.items() if k != missing}
    assert KvCacheLayout.from_header(GgufHeader.parse(io.BytesIO(gguf_bytes(metadata)))) is None


def test_per_layer_heads_of_the_wrong_length_have_no_layout():
    metadata = {**QWEN3_4B_GGUF, "qwen3.attention.head_count_kv": [8, 8]}
    assert KvCacheLayout.from_header(GgufHeader.parse(io.BytesIO(gguf_bytes(metadata)))) is None
