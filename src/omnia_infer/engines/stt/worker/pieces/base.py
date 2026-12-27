"""What a recogniser extends whose model was trained on short clips, or has a bounded window.

    HeardToken       one token of a piece, with its times
    HeardPiece       what is said in one piece
    PieceRecogniser  a recording cut at its quietest moments, a segment a piece, its words joined
                     from their tokens
"""

from __future__ import annotations

import abc
import dataclasses
import math
from typing import Any, ClassVar, Optional

from omnia_infer.engines.stt.worker.audio import SAMPLE_RATE
from omnia_infer.engines.stt.worker.base import Recogniser, Recognition
from omnia_infer.engines.stt.worker.pieces.splitter import SilenceSplitter
from omnia_infer.engines.stt.worker.transcript_rows import RecognisedSegment, RecognisedWord
from omnia_infer.engines.stt.worker.transcription import RecognitionRequest


@dataclasses.dataclass(frozen=True)
class HeardToken:
    """One that starts with a space starts a word."""

    text: str
    #: Seconds from the piece's start.
    start: float
    end: float
    #: Its natural-log probability; None where the model says none.
    logprob: Optional[float] = None


@dataclasses.dataclass(frozen=True)
class HeardPiece:
    text: str
    #: None for a model that does not say when it heard what: its segments have no words.
    tokens: tuple[HeardToken, ...] = ()


class PieceRecogniser(Recogniser):
    """Cuts a long recording where it is silent, and puts what an engine hears together again."""

    #: The longest piece decoded at once.
    piece_seconds: ClassVar[float]

    @abc.abstractmethod
    def hear(self, piece: Any) -> HeardPiece:
        """What is said in ``piece``, 16 kHz samples; an empty text where nothing is."""

    def recognise(self, samples: Any, request: RecognitionRequest) -> Recognition:
        segments = []
        for offset, piece in SilenceSplitter(self.piece_seconds).pieces(samples):
            heard = self.hear(piece)
            if heard.text:
                segments.append(self._segment(heard, offset / SAMPLE_RATE,
                                              len(piece) / SAMPLE_RATE))
        return Recognition(tuple(segments))

    @classmethod
    def _segment(cls, heard: HeardPiece, offset: float, seconds: float) -> RecognisedSegment:
        words = cls._words(heard.tokens, offset)
        return RecognisedSegment(
            start=words[0].start if words else offset,
            end=words[-1].end if words else offset + seconds, text=heard.text, words=words,
            avg_logprob=cls._mean_logprob(heard.tokens))

    @classmethod
    def _words(cls, tokens: tuple[HeardToken, ...], offset: float) -> tuple[RecognisedWord, ...]:
        words: list[list[HeardToken]] = []
        for token in tokens:
            if not words or token.text.startswith(" "):
                words.append([])
            words[-1].append(token)
        joined = []
        for word in words:
            logprob = cls._mean_logprob(word)
            joined.append(RecognisedWord(
                "".join(token.text for token in word), offset + word[0].start,
                offset + word[-1].end, 1.0 if logprob is None else math.exp(logprob)))
        return tuple(joined)

    @staticmethod
    def _mean_logprob(tokens: "tuple[HeardToken, ...] | list[HeardToken]") -> Optional[float]:
        known = [token.logprob for token in tokens if token.logprob is not None]
        return sum(known) / len(known) if known else None
