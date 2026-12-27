"""The reference side of a sounds check: the phonemes a text should sound like (D46), read by
the speech worker for a phoneme recogniser only.

    phonemizer.py  Phonemizer (the ABC), WordPhonemes
    selector.py    PhonemizerSelector: the one place that chooses (OMNIA_INFER_G2P)
    espeak/        EspeakPhonemizer: espeak-ng through ctypes (the lv-60 recogniser's alphabet)
    cmudict/       CmudictPhonemizer: the CMU dictionary, pure Python (the fallback)
"""

from omnia_infer.engines.stt.worker.phonemes.cmudict import CmudictPhonemizer
from omnia_infer.engines.stt.worker.phonemes.espeak import EspeakPhonemizer
from omnia_infer.engines.stt.worker.phonemes.phonemizer import Phonemizer, WordPhonemes
from omnia_infer.engines.stt.worker.phonemes.selector import PhonemizerSelector

__all__ = ["CmudictPhonemizer", "EspeakPhonemizer", "Phonemizer", "PhonemizerSelector",
           "WordPhonemes"]
