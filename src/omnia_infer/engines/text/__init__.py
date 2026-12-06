"""Text engines: llama.cpp, MLX, vLLM — chosen by omnia-infer, never by the learner (D6).

    base.py               TextEngine: the kind base (chat/completions paths)
    llamacpp.py           LlamaCppEngine: portable, every platform and mode
    mlx.py                MlxEngine: Apple Silicon GPU only
    vllm.py               VllmEngine: Linux CUDA only, catalog variants (D6)
    context_overflow.py   ContextOverflow: a clear "send less" message for a 400 the GPU gave
"""

from omnia_infer.engines.text import llamacpp, mlx, vllm  # noqa: F401 - registers the engines
from omnia_infer.engines.text.base import TextEngine
from omnia_infer.engines.text.context_overflow import ContextOverflow

__all__ = ["ContextOverflow", "TextEngine"]
