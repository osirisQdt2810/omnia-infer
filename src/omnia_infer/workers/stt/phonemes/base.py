"""What a G2P is: one ``Phonemizer`` subclass per implementation (D46).

    WordPhonemes   one word of a reference text and its phonemes (none: an unknown word)
    Phonemizer     the ABC: whether it can run here, and a text's phonemes word by word
"""

from __future__ import annotations

import abc
import dataclasses
import re
from typing import ClassVar

#: A word of a reference text: letters (any script), digits and inner apostrophes.
WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")


@dataclasses.dataclass(frozen=True)
class WordPhonemes:
    """One word as written, and its phonemes; ``()`` when the G2P does not know it."""

    word: str
    phonemes: tuple[str, ...]


class Phonemizer(abc.ABC):
    """Turns the text an answer should be into the phonemes it should sound like."""

    #: The alphabet its phonemes are in (``espeak-ipa``, ``cmudict-ipa``).
    inventory: ClassVar[str] = ""

    @abc.abstractmethod
    def available(self) -> bool:
        """Whether it can run here (its library loads, its data is there)."""

    @abc.abstractmethod
    def word(self, word: str, language: str) -> tuple[str, ...]:
        """One word's phonemes; ``()`` when it does not know the word."""

    def words(self, text: str, language: str) -> tuple[WordPhonemes, ...]:
        """``text``'s words, in order, each with its phonemes."""
        return tuple(WordPhonemes(found, self.word(found, language))
                     for found in WORD.findall(text))
