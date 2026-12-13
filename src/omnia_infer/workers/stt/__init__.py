"""The speech-recognition worker (faster-whisper; mlx-whisper on Apple silicon's GPU), run by
``python -m omnia_infer.workers.stt``.

    __main__.py         the process entry point: ``app.main()``
    app.py              WhisperApp, main(), parse_args(), recogniser_for(): a WorkerServer front
                        for ``POST /v1/audio/...``; ``--engine`` picks the recogniser
    whisper.py          WhisperWorker, RecognitionRequest, Recogniser, FasterWhisperRecogniser,
                        PyAvCompat, RequestError: one model, loaded once
    metal.py            MlxRecogniser, PcmDecoder: Whisper on Metal through mlx-whisper (0.20)
    transcript_rows.py  TranscriptRows, RecognisedSegment, RecognisedWord, RecognisedInfo:
                        segments and words as OpenAI-shaped rows
"""

from omnia_infer.workers.stt.app import WhisperApp, main, parse_args, recogniser_for
from omnia_infer.workers.stt.metal import MlxRecogniser, PcmDecoder
from omnia_infer.workers.stt.transcript_rows import (
    RecognisedInfo,
    RecognisedSegment,
    RecognisedWord,
    TranscriptRows,
)
from omnia_infer.workers.stt.whisper import (
    FasterWhisperRecogniser,
    PyAvCompat,
    Recogniser,
    RecognitionRequest,
    RequestError,
    WhisperWorker,
)

__all__ = ["FasterWhisperRecogniser", "MlxRecogniser", "PcmDecoder", "PyAvCompat",
           "RecognisedInfo", "RecognisedSegment", "RecognisedWord", "RecognitionRequest",
           "Recogniser", "RequestError", "TranscriptRows", "WhisperApp", "WhisperWorker", "main",
           "parse_args", "recogniser_for"]
