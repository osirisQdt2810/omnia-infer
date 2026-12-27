"""The CMU Pronouncing Dictionary in pure Python: the fallback G2P (D46).

    dictionary.py  CmudictPhonemizer, ARPABET_IPA: the dictionary file read as IPA
"""

from omnia_infer.engines.stt.worker.phonemes.cmudict.phonemizer import (
    ARPABET_IPA,
    CmudictPhonemizer,
)

__all__ = ["ARPABET_IPA", "CmudictPhonemizer"]
