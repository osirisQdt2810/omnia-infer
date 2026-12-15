"""The speech backends: one :class:`Recogniser` subclass per speech engine, registered under the
engine's own name, which the worker's ``--engine`` picks (D45).

    base.py         Recogniser (the ABC), Recognition, RECOGNISERS, register_recogniser
    whisper_ct2.py  FasterWhisperRecogniser: ``faster_whisper``, Whisper on CTranslate2
    whisper_mlx.py  MlxRecogniser: ``mlx_whisper``, Whisper on Apple silicon's GPU (0.20)

Importing the package registers every backend; each imports its runtime's packages inside its
methods only, so any engine's env can import all of them.
"""

from omnia_infer.workers.stt.recognisers.base import (
    RECOGNISERS,
    Recogniser,
    Recognition,
    register_recogniser,
)
from omnia_infer.workers.stt.recognisers.whisper_ct2 import FasterWhisperRecogniser
from omnia_infer.workers.stt.recognisers.whisper_mlx import MlxRecogniser

__all__ = ["RECOGNISERS", "FasterWhisperRecogniser", "MlxRecogniser", "Recogniser",
           "Recognition", "register_recogniser"]
