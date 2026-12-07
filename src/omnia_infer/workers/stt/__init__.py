"""The speech-recognition worker (faster-whisper), run by ``omnia_infer.inference.engines.stt``.

    whisper_worker.py   WhisperWorker: one model, loaded once, one transcription at a time
    transcript_rows.py  TranscriptRows: segments and words as OpenAI-shaped rows
    pyav_compat.py      PyAvCompat: faster-whisper's ``av.open`` call on PyAV 19
    whisper_main.py     main(): the process entry point (``python -m omnia_infer.workers.stt.
                        whisper_main``), a :class:`~omnia_infer.workers.common.WorkerServer` front
"""

from omnia_infer.workers.stt.pyav_compat import PyAvCompat
from omnia_infer.workers.stt.transcript_rows import TranscriptRows
from omnia_infer.workers.stt.whisper_worker import RequestError, WhisperWorker

__all__ = ["PyAvCompat", "RequestError", "TranscriptRows", "WhisperWorker"]
