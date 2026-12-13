"""Speech-to-text engines.

    faster_whisper.py   FasterWhisperEngine: Whisper on CTranslate2, CPU everywhere, CUDA on GPU
    mlx_whisper.py      MlxWhisperEngine: Whisper on MLX, Apple silicon's GPU (0.20)
"""

from omnia_infer.inference.engines.stt.faster_whisper import FasterWhisperEngine
from omnia_infer.inference.engines.stt.mlx_whisper import MlxWhisperEngine

__all__ = ["FasterWhisperEngine", "MlxWhisperEngine"]
