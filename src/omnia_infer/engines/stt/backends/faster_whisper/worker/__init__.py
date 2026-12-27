"""``faster_whisper``: Whisper on CTranslate2.

    backend.py  FasterWhisperRecogniser
"""

from omnia_infer.engines.stt.backends.faster_whisper.worker.recogniser import (
    FasterWhisperRecogniser,
)

__all__ = ["FasterWhisperRecogniser"]
