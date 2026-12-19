"""The speech-recognition worker, run by ``python -m omnia_infer.workers.stt --engine <name>``:
one model behind one :class:`~omnia_infer.workers.stt.recognisers.Recogniser` (D45).

    __main__.py         the process entry point: ``app.main()``
    app.py              SpeechApp, main(), parse_args(), recogniser_for(): a WorkerServer front
                        for ``POST /v1/audio/...``; ``--engine`` picks the recogniser
    transcription.py    SpeechWorker, RecognitionRequest, RequestError: one model, loaded once
    audio.py            PcmDecoder, PyAvCompat, SilenceSplitter: a request's audio as 16 kHz
                        mono samples, and a long take in pieces
    transcript_rows.py  TranscriptRows, RecognisedSegment, RecognisedWord, RecognisedInfo:
                        segments and words as OpenAI-shaped rows
    stream_sessions.py  StreamSessions: the open live transcriptions, ``POST /v1/audio/stream``
                        (1.5, D50)
    recognisers/        the backends: the Recogniser ABC and one subclass per engine
    streaming/          a live transcription's decoder: the Streamer ABC, the generic one
    phonemes/           the reference G2P for a phoneme recogniser: Phonemizer and its selector
"""

from omnia_infer.workers.stt.app import (
    SpeechApp,
    main,
    parse_args,
    phonemizer_for,
    recogniser_for,
)
from omnia_infer.workers.stt.audio import PcmDecoder, PyAvCompat, SilenceSplitter
from omnia_infer.workers.stt.recognisers import (
    RECOGNISERS,
    FasterWhisperRecogniser,
    MlxRecogniser,
    NemoCacheAwareStreamer,
    NemoRecogniser,
    ParakeetMlxRecogniser,
    ParakeetMlxStreamer,
    RecognisedPhoneme,
    Recogniser,
    Recognition,
    SherpaOnnxRecogniser,
    Wav2Vec2PhonemeRecogniser,
    register_recogniser,
)
from omnia_infer.workers.stt.stream_sessions import StreamSessions
from omnia_infer.workers.stt.streaming import RedecodeStreamer, Streamer
from omnia_infer.workers.stt.transcript_rows import (
    RecognisedInfo,
    RecognisedSegment,
    RecognisedWord,
    TranscriptRows,
)
from omnia_infer.workers.stt.transcription import RecognitionRequest, RequestError, SpeechWorker

__all__ = ["RECOGNISERS", "FasterWhisperRecogniser", "MlxRecogniser", "NemoCacheAwareStreamer",
           "NemoRecogniser", "ParakeetMlxRecogniser", "ParakeetMlxStreamer", "PcmDecoder",
           "PyAvCompat", "RecognisedInfo", "RecognisedPhoneme", "RecognisedSegment",
           "RecognisedWord", "Recogniser", "Recognition", "RecognitionRequest", "RedecodeStreamer",
           "RequestError", "SherpaOnnxRecogniser", "SilenceSplitter", "SpeechApp", "SpeechWorker",
           "StreamSessions", "Streamer", "TranscriptRows", "Wav2Vec2PhonemeRecogniser", "main",
           "parse_args", "phonemizer_for", "recogniser_for", "register_recogniser"]
