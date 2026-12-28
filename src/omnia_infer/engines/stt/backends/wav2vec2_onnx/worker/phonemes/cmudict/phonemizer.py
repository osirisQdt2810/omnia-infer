"""The CMU Pronouncing Dictionary in pure Python: the fallback G2P (D46).

General American English only, from the dictionary file the phoneme variants fetch beside their
weights (``g2p/cmudict.dict``, BSD-style licence). ARPAbet is mapped to IPA close to espeak-ng's
(``ER1`` -> ``ˈɜː``, ``ER0`` -> ``ɚ``, ``AH0`` -> ``ə``), a primary or secondary stress mark on
its vowel. The first pronunciation of a word is taken; a word it does not hold (a name, a number,
another language) has no phonemes.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Optional

from omnia_infer.engines.stt.backends.wav2vec2_onnx.worker.phonemes.base import Phonemizer

#: Every ARPAbet phone (stress digits stripped) as IPA.
ARPABET_IPA = {
    "AA": "ɑː", "AE": "æ", "AH": "ʌ", "AO": "ɔː", "AW": "aʊ", "AY": "aɪ", "EH": "ɛ", "ER": "ɜː",
    "EY": "eɪ", "IH": "ɪ", "IY": "iː", "OW": "oʊ", "OY": "ɔɪ", "UH": "ʊ", "UW": "uː",
    "B": "b", "CH": "tʃ", "D": "d", "DH": "ð", "F": "f", "G": "ɡ", "HH": "h", "JH": "dʒ",
    "K": "k", "L": "l", "M": "m", "N": "n", "NG": "ŋ", "P": "p", "R": "ɹ", "S": "s", "SH": "ʃ",
    "T": "t", "TH": "θ", "V": "v", "W": "w", "Y": "j", "Z": "z", "ZH": "ʒ",
}
#: Unstressed vowels that reduce: ``AH0`` is schwa, ``ER0`` the r-coloured schwa.
REDUCED = {"AH0": "ə", "ER0": "ɚ"}
STRESS = {"1": "ˈ", "2": "ˌ"}


#: Endings a word may carry after an apostrophe and still be read as the word before it.
_CLITICS = frozenset({"s", "re", "ve", "ll", "d", "m", "t"})

class CmudictPhonemizer(Phonemizer):
    """Words looked up in the CMU dictionary at ``path``, read once on first use."""

    inventory = "cmudict-ipa"

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._entries: Optional[dict[str, tuple[str, ...]]] = None
        self._lock = threading.Lock()

    def available(self) -> bool:
        return self.path.is_file()

    def word(self, word: str, language: str) -> tuple[str, ...]:
        if not (language or "en").lower().startswith("en"):
            return ()
        entries = self._dictionary()
        key = word.lower().replace("’", "'")
        found = entries.get(key, ())
        if found or "'" not in key:
            return found
        # Without its clitic ("'s", "'ll", …) first: joined, "he'll" would be read as "hell". Then
        # joined: an interjection or a dialect spelling the dictionary keeps without its
        # apostrophe ("d'oh" is listed as "doh").
        head, _, tail = key.rpartition("'")
        base = entries.get(head, ()) if tail in _CLITICS else ()
        return base or entries.get(key.replace("'", ""), ())

    def _dictionary(self) -> dict[str, tuple[str, ...]]:
        with self._lock:
            if self._entries is None:
                self._entries = self._read() if self.available() else {}
            return self._entries

    def _read(self) -> dict[str, tuple[str, ...]]:
        entries: dict[str, tuple[str, ...]] = {}
        with open(self.path, encoding="utf-8", errors="replace") as handle:
            for line in handle:
                fields = line.split("#", 1)[0].split()
                if len(fields) < 2 or "(" in fields[0]:
                    continue  # a blank line, or a second pronunciation ("word(2)")
                entries.setdefault(fields[0].lower(), self.ipa(fields[1:]))
        return entries

    @staticmethod
    def ipa(phones: list[str]) -> tuple[str, ...]:
        """ARPAbet phones (``S ER1 F``) as IPA (``s ˈɜː f``); an unknown phone is kept as is."""
        out = []
        for phone in phones:
            if phone in REDUCED:
                out.append(REDUCED[phone])
                continue
            base, stress = phone.rstrip("012"), phone[len(phone.rstrip("012")):]
            out.append(STRESS.get(stress, "") + ARPABET_IPA.get(base, phone.lower()))
        return tuple(out)
