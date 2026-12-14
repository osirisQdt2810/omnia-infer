"""Text engines: llama.cpp, MLX, vLLM, vllm-metal — chosen by omnia-infer, never by the learner (D6).

    llamacpp.py     LlamaCppEngine (+ ContextOverflow): portable, every platform and mode
    mlx.py          MlxEngine: Apple Silicon GPU only
    vllm.py         VllmEngine: Linux CUDA only, catalog variants (D6)
    vllm_metal.py   VllmMetalEngine: vLLM through its Metal plugin, Apple Silicon GPU only (D42)
    gguf_header.py  GgufHeader, GgufError: a GGUF file's metadata, read from its header
    kv_cache.py     KvCacheLayout, AttentionLayer, BYTES_PER_ELEMENT: what llama.cpp's KV
                    cache takes for a window
"""

from omnia_infer.inference.engines.text.gguf_header import GgufError, GgufHeader
from omnia_infer.inference.engines.text.kv_cache import (
    BYTES_PER_ELEMENT,
    AttentionLayer,
    KvCacheLayout,
)
from omnia_infer.inference.engines.text.llamacpp import ContextOverflow, LlamaCppEngine
from omnia_infer.inference.engines.text.mlx import MlxEngine
from omnia_infer.inference.engines.text.vllm import VllmEngine
from omnia_infer.inference.engines.text.vllm_metal import VllmMetalEngine

__all__ = ["BYTES_PER_ELEMENT", "AttentionLayer", "ContextOverflow", "GgufError", "GgufHeader",
           "KvCacheLayout", "LlamaCppEngine", "MlxEngine", "VllmEngine", "VllmMetalEngine"]
