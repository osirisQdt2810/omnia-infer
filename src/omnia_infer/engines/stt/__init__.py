"""Speech-to-text engines.

    base.py             SpeechToTextEngine: the kind base (transcription path, word timestamps)
    faster_whisper.py   FasterWhisperEngine: Whisper on CTranslate2, CPU everywhere, CUDA on GPU
"""

from omnia_infer.engines.stt import faster_whisper  # noqa: F401 - registers the engine
from omnia_infer.engines.stt.base import SpeechToTextEngine

__all__ = ["SpeechToTextEngine"]
