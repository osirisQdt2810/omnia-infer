"""The CMU Pronouncing Dictionary in pure Python: the fallback G2P (D46).

    phonemizer.py  The CMU Pronouncing Dictionary in pure Python: the fallback G2P (D46).
"""

from omnia_infer.engines.stt.worker.phonemes.cmudict.phonemizer import (
    ARPABET_IPA,
    CmudictPhonemizer,
)

__all__ = ["ARPABET_IPA", "CmudictPhonemizer"]
