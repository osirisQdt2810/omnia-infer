"""``faster_whisper``: Whisper on CTranslate2.

    recogniser.py  Runs Whisper with the faster-whisper library.
"""

from omnia_infer.engines.stt.backends.faster_whisper.worker.recogniser import (
    FasterWhisperRecogniser,
)

__all__ = ["FasterWhisperRecogniser"]
