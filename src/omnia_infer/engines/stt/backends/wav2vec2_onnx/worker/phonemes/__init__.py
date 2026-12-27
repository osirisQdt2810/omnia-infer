"""The reference side of a sounds check: the phonemes a text should sound like (D46), read by
the speech worker for a phoneme recogniser only.

    selector.py  PhonemizerSelector: the one place that chooses (OMNIA_INFER_G2P)
    espeak/      EspeakPhonemizer: espeak-ng through ctypes (the lv-60 recogniser's alphabet)
    cmudict/     CmudictPhonemizer: the CMU dictionary, pure Python (the fallback)
    base.py      What a G2P is: one ``Phonemizer`` subclass per implementation (D46).
"""

from omnia_infer.engines.stt.backends.wav2vec2_onnx.worker.phonemes.base import (
           Phonemizer,
           WordPhonemes,
)
from omnia_infer.engines.stt.backends.wav2vec2_onnx.worker.phonemes.cmudict import CmudictPhonemizer
from omnia_infer.engines.stt.backends.wav2vec2_onnx.worker.phonemes.espeak import EspeakPhonemizer
from omnia_infer.engines.stt.backends.wav2vec2_onnx.worker.phonemes.selector import (
           PhonemizerSelector,
)

__all__ = ["CmudictPhonemizer", "EspeakPhonemizer", "Phonemizer", "PhonemizerSelector",
           "WordPhonemes"]
