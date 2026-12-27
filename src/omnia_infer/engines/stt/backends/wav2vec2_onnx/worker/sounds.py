"""What a model of sounds says that a model of words does not (1.2, D46; 1.4, D49).

    HeardPhoneme      one phoneme heard, with its time and probability
    SoundRecognition  a recognition, with the phonemes heard
    SoundScore        how likely a candidate is by its phonemes, and which they are
    ReferenceSounds   the sounds a text should have, as the G2P gives them, and the reply's fields
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

from omnia_infer.engines.stt.backends.wav2vec2_onnx.worker.phonemes.base import Phonemizer
from omnia_infer.engines.stt.worker.base import Recognition
from omnia_infer.engines.stt.worker.transcription import (
    PROBABILITY_FLOOR,
    CandidateScore,
    ReplyRequest,
)


@dataclasses.dataclass(frozen=True)
class HeardPhoneme:
    """Its symbol in the recogniser's alphabet, where it was heard, and how sure."""

    symbol: str
    start: float
    end: float
    probability: float


@dataclasses.dataclass(frozen=True)
class SoundRecognition(Recognition):
    phonemes: tuple[HeardPhoneme, ...] = ()


@dataclasses.dataclass(frozen=True)
class SoundScore(CandidateScore):
    """The mean is over the candidate's phonemes, listed in the recogniser's own alphabet."""

    phonemes: tuple[str, ...] = ()

    @classmethod
    def unscored(cls, text: str) -> "SoundScore":
        """Of a candidate with a word nobody can turn into phonemes: the floor."""
        return cls(text, round(math.log(PROBABILITY_FLOOR), 4), 0)

    def row(self) -> dict[str, Any]:
        return {**super().row(), "phonemes": list(self.phonemes)}


class ReferenceSounds:
    def __init__(self, phonemizer: Phonemizer, inventory: str) -> None:
        self.phonemizer = phonemizer
        #: The alphabet the model hears in; the phonemizer may write in another.
        self.inventory = inventory

    def of_candidate(self, text: str, language: str) -> tuple[str, ...]:
        """``text``'s phonemes, its words' in order; ``()`` when it has no word, or one the G2P
        does not know (a candidate cannot be scored on part of its sounds)."""
        words = self.phonemizer.words(text, language)
        if not words or not all(row.phonemes for row in words):
            return ()
        return tuple(phoneme for row in words for phoneme in row.phonemes)

    def fields(self, found: SoundRecognition, wanted: ReplyRequest) -> dict[str, Any]:
        """What a reply says beside the text (D46): the alphabet, the reference text's phonemes
        word by word (when one was sent) and, for ``verbose_json``, each phoneme heard with its
        time and probability."""
        fields: dict[str, Any] = {"phoneme_inventory": self.inventory}
        if wanted.reference_text.strip():
            fields["reference_phonemes"] = [
                {"word": row.word, "phonemes": list(row.phonemes)}
                for row in self.phonemizer.words(wanted.reference_text,
                                                 found.info.language or "en")]
            if self.phonemizer.inventory != self.inventory:
                fields["reference_inventory"] = self.phonemizer.inventory
        if wanted.response_format == "verbose_json":
            fields["phonemes"] = [{"phoneme": p.symbol, "start": round(p.start, 2),
                                   "end": round(p.end, 2),
                                   "probability": round(p.probability, 3)}
                                  for p in found.phonemes]
        return fields
