"""Text engines: llama.cpp, MLX, vLLM — chosen by omnia-infer, never by the learner (D6).

    llamacpp.py   LlamaCppEngine (+ ContextOverflow): portable, every platform and mode
    mlx.py        MlxEngine: Apple Silicon GPU only
    vllm.py       VllmEngine: Linux CUDA only, catalog variants (D6)
"""

from omnia_infer.inference.engines.text.llamacpp import ContextOverflow, LlamaCppEngine
from omnia_infer.inference.engines.text.mlx import MlxEngine
from omnia_infer.inference.engines.text.vllm import VllmEngine

__all__ = ["ContextOverflow", "LlamaCppEngine", "MlxEngine", "VllmEngine"]
