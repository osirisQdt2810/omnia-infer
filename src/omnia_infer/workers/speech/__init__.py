"""The speech-recognition worker's parts (faster-whisper).

    whisper_worker.py   WhisperWorker: one model, loaded once, one transcription at a time
    transcript_rows.py  TranscriptRows: segments and words as OpenAI-shaped rows
    pyav_compat.py      PyAvCompat: faster-whisper's ``av.open`` call on PyAV 19
"""

from omnia_infer.workers.speech.pyav_compat import PyAvCompat
from omnia_infer.workers.speech.transcript_rows import TranscriptRows
from omnia_infer.workers.speech.whisper_worker import RequestError, WhisperWorker

__all__ = ["PyAvCompat", "RequestError", "TranscriptRows", "WhisperWorker"]
