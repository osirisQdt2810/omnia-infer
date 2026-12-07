"""Speech-to-text engines.

    faster_whisper.py   FasterWhisperEngine: Whisper on CTranslate2, CPU everywhere, CUDA on GPU
"""

from omnia_infer.inference.engines.stt.faster_whisper import FasterWhisperEngine

__all__ = ["FasterWhisperEngine"]
