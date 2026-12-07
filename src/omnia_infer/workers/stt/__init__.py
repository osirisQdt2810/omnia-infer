"""The speech-recognition worker (faster-whisper), run by ``python -m omnia_infer.workers.stt``.

    __main__.py         the process entry point: ``app.main()``
    app.py              WhisperApp, main(): a WorkerServer front for ``POST /v1/audio/...``
    whisper.py          WhisperWorker, PyAvCompat, RequestError: one model, loaded once
    transcript_rows.py  TranscriptRows: segments and words as OpenAI-shaped rows
"""

from omnia_infer.workers.stt.app import WhisperApp, main
from omnia_infer.workers.stt.transcript_rows import TranscriptRows
from omnia_infer.workers.stt.whisper import PyAvCompat, RequestError, WhisperWorker

__all__ = ["PyAvCompat", "RequestError", "TranscriptRows", "WhisperApp", "WhisperWorker", "main"]
