"""The speech backends: one :class:`Recogniser` subclass per speech engine, registered under the
engine's own name, which the worker's ``--engine`` picks (D45).

    base.py       Recogniser (the ABC), Recognition, RecognisedPhoneme, SoundScores,
                  RECOGNISERS, register_recogniser
    whisper_ct2/  FasterWhisperRecogniser: ``faster_whisper``, Whisper on CTranslate2
    whisper_mlx/  MlxRecogniser: ``mlx_whisper``, Whisper on Apple silicon's GPU (0.20)
    parakeet/     ParakeetMlxRecogniser: ``parakeet_mlx``, Parakeet TDT on Apple's GPU (1.2),
                  and ParakeetMlxStreamer, its cache-aware live decoder (1.5)
    nemo/         NemoRecogniser: ``nemo``, NeMo models on a CUDA GPU, and NemoCacheAwareStreamer,
                  its cache-aware live decoder (1.5)
    sherpa/       SherpaOnnxRecogniser: ``sherpa_onnx``, Parakeet TDT int8 and Moonshine on a
                  CPU (1.2)
    wav2vec2/     Wav2Vec2PhonemeRecogniser: ``wav2vec2_onnx``, phonemes on a CPU (1.2, D46),
                  and candidates' phonemes scored by CTC forced alignment (1.4, D49)

Each backend is a subpackage of its own, its module ``backend.py``.

Importing the package registers every backend; each imports its runtime's packages inside its
methods only, so any engine's env can import all of them.
"""

from omnia_infer.workers.stt.recognisers.base import (
    RECOGNISERS,
    RecognisedPhoneme,
    Recogniser,
    Recognition,
    SoundScores,
    register_recogniser,
)
from omnia_infer.workers.stt.recognisers.nemo import NemoCacheAwareStreamer, NemoRecogniser
from omnia_infer.workers.stt.recognisers.parakeet import (
    ParakeetMlxRecogniser,
    ParakeetMlxStreamer,
)
from omnia_infer.workers.stt.recognisers.sherpa import SherpaOnnxRecogniser
from omnia_infer.workers.stt.recognisers.wav2vec2 import Wav2Vec2PhonemeRecogniser
from omnia_infer.workers.stt.recognisers.whisper_ct2 import FasterWhisperRecogniser
from omnia_infer.workers.stt.recognisers.whisper_mlx import MlxRecogniser

__all__ = ["RECOGNISERS", "FasterWhisperRecogniser", "MlxRecogniser", "NemoCacheAwareStreamer",
           "NemoRecogniser", "ParakeetMlxRecogniser", "ParakeetMlxStreamer", "RecognisedPhoneme",
           "Recogniser", "Recognition", "SherpaOnnxRecogniser", "SoundScores",
           "Wav2Vec2PhonemeRecogniser", "register_recogniser"]
