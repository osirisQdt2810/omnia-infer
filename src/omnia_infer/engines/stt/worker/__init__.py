"""The speech-recognition worker, run by ``python -m omnia_infer.engines.stt.worker --engine <name>``:
one model behind one :class:`~omnia_infer.engines.stt.worker.Recogniser` (D45).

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

from omnia_infer.engines.stt.faster_whisper.worker.backend import FasterWhisperRecogniser
from omnia_infer.engines.stt.mlx_whisper.worker.backend import MlxRecogniser
from omnia_infer.engines.stt.nemo.worker.backend import NemoRecogniser
from omnia_infer.engines.stt.nemo.worker.streamer import NemoCacheAwareStreamer
from omnia_infer.engines.stt.parakeet_mlx.worker.backend import ParakeetMlxRecogniser
from omnia_infer.engines.stt.parakeet_mlx.worker.streamer import ParakeetMlxStreamer
from omnia_infer.engines.stt.sherpa_onnx.worker.backend import SherpaOnnxRecogniser
from omnia_infer.engines.stt.wav2vec2_onnx.worker.backend import Wav2Vec2PhonemeRecogniser
from omnia_infer.engines.stt.worker.app import (
    SpeechApp,
    main,
    parse_args,
    phonemizer_for,
    recogniser_for,
)
from omnia_infer.engines.stt.worker.audio import PcmDecoder, PyAvCompat, SilenceSplitter
from omnia_infer.engines.stt.worker.recogniser import (
    RECOGNISERS,
    RecognisedPhoneme,
    Recogniser,
    Recognition,
    register_recogniser,
)
from omnia_infer.engines.stt.worker.stream_sessions import StreamSessions
from omnia_infer.engines.stt.worker.streaming.redecode.streamer import RedecodeStreamer
from omnia_infer.engines.stt.worker.streaming.streamer import Streamer
from omnia_infer.engines.stt.worker.transcript_rows import (
    RecognisedInfo,
    RecognisedSegment,
    RecognisedWord,
    TranscriptRows,
)
from omnia_infer.engines.stt.worker.transcription import (
    RecognitionRequest,
    RequestError,
    SpeechWorker,
)

__all__ = ["RECOGNISERS", "FasterWhisperRecogniser", "MlxRecogniser", "NemoCacheAwareStreamer",
           "NemoRecogniser", "ParakeetMlxRecogniser", "ParakeetMlxStreamer", "PcmDecoder",
           "PyAvCompat", "RecognisedInfo", "RecognisedPhoneme", "RecognisedSegment",
           "RecognisedWord", "Recogniser", "Recognition", "RecognitionRequest", "RedecodeStreamer",
           "RequestError", "SherpaOnnxRecogniser", "SilenceSplitter", "SpeechApp", "SpeechWorker",
           "StreamSessions", "Streamer", "TranscriptRows", "Wav2Vec2PhonemeRecogniser", "main",
           "parse_args", "phonemizer_for", "recogniser_for", "register_recogniser"]
