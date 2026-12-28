"""Whisper on CTranslate2 inside its environment.

    recogniser.py   Runs a Whisper model on a recording.
    pyav_compat.py  Lets faster-whisper open audio with a newer PyAV.
"""

from omnia_infer.engines.stt.backends.faster_whisper.worker.recogniser import (
    FasterWhisperRecogniser,
)

__all__ = ["FasterWhisperRecogniser"]
