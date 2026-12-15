"""The speech-recognition worker, run by ``python -m omnia_infer.workers.stt --engine <name>``:
one model behind one :class:`~omnia_infer.workers.stt.recognisers.Recogniser` (D45).

    __main__.py         the process entry point: ``app.main()``
    app.py              SpeechApp, main(), parse_args(), recogniser_for(): a WorkerServer front
                        for ``POST /v1/audio/...``; ``--engine`` picks the recogniser
    transcription.py    SpeechWorker, RecognitionRequest, RequestError: one model, loaded once
    audio.py            PcmDecoder, PyAvCompat: a request's audio as 16 kHz mono samples
    transcript_rows.py  TranscriptRows, RecognisedSegment, RecognisedWord, RecognisedInfo:
                        segments and words as OpenAI-shaped rows
    recognisers/        the backends: the Recogniser ABC and one subclass per engine
"""

from omnia_infer.workers.stt.app import SpeechApp, main, parse_args, recogniser_for
from omnia_infer.workers.stt.audio import PcmDecoder, PyAvCompat
from omnia_infer.workers.stt.recognisers import (
    RECOGNISERS,
    FasterWhisperRecogniser,
    MlxRecogniser,
    Recogniser,
    Recognition,
    register_recogniser,
)
from omnia_infer.workers.stt.transcript_rows import (
    RecognisedInfo,
    RecognisedSegment,
    RecognisedWord,
    TranscriptRows,
)
from omnia_infer.workers.stt.transcription import RecognitionRequest, RequestError, SpeechWorker

__all__ = ["RECOGNISERS", "FasterWhisperRecogniser", "MlxRecogniser", "PcmDecoder", "PyAvCompat",
           "RecognisedInfo", "RecognisedSegment", "RecognisedWord", "Recognition",
           "RecognitionRequest", "Recogniser", "RequestError", "SpeechApp", "SpeechWorker",
           "TranscriptRows", "main", "parse_args", "recogniser_for", "register_recogniser"]
