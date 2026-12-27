"""The one place a G2P implementation is chosen (D43's shape, D46).

``OMNIA_INFER_G2P`` (put on the worker's command line as ``--g2p`` by the phoneme engine):
``auto`` takes espeak-ng when its library loads, else the CMU dictionary, with one warning;
``espeak`` is the same, but says the fallback was not asked for; ``cmudict`` forces the
dictionary.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Mapping, Optional

from omnia_infer.engines.stt.backends.wav2vec2_onnx.worker.phonemes.base import Phonemizer
from omnia_infer.engines.stt.backends.wav2vec2_onnx.worker.phonemes.cmudict import CmudictPhonemizer
from omnia_infer.engines.stt.backends.wav2vec2_onnx.worker.phonemes.espeak import EspeakPhonemizer

CHOICES = ("auto", "espeak", "cmudict")


class PhonemizerSelector:
    """Picks the G2P for ``choice``; the CMU dictionary is ``data_dir / "cmudict.dict"``."""

    def __init__(self, choice: str, data_dir: Path,
                 voices: Optional[Mapping[str, str]] = None) -> None:
        self.choice = choice if choice in CHOICES else "auto"
        self.data_dir = Path(data_dir)
        self.voices = voices

    def select(self) -> Phonemizer:
        cmudict = CmudictPhonemizer(self.data_dir / "cmudict.dict")
        if self.choice == "cmudict":
            return cmudict
        espeak = EspeakPhonemizer(self.voices)
        if espeak.available():
            return espeak
        asked = "" if self.choice == "auto" else " (OMNIA_INFER_G2P=espeak)"
        print(f"espeak-ng cannot be used{asked}: {espeak.error}; reference phonemes come from "
              "the CMU dictionary (English only)", file=sys.stderr, flush=True)
        return cmudict
