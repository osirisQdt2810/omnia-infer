"""The reference side of a sounds check: the phonemes a text should sound like (D46), read by
the speech worker for a phoneme recogniser only.

    base.py      Phonemizer (the ABC), WordPhonemes
    espeak.py    EspeakPhonemizer: espeak-ng through ctypes (the lv-60 recogniser's alphabet)
    cmudict.py   CmudictPhonemizer: the CMU dictionary, pure Python (the fallback)
    selector.py  PhonemizerSelector: the one place that chooses (OMNIA_INFER_G2P)
"""

from omnia_infer.workers.stt.phonemes.base import Phonemizer, WordPhonemes
from omnia_infer.workers.stt.phonemes.cmudict import CmudictPhonemizer
from omnia_infer.workers.stt.phonemes.espeak import EspeakPhonemizer
from omnia_infer.workers.stt.phonemes.selector import PhonemizerSelector

__all__ = ["CmudictPhonemizer", "EspeakPhonemizer", "Phonemizer", "PhonemizerSelector",
           "WordPhonemes"]
