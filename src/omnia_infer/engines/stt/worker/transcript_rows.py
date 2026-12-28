"""A recogniser's segments and words, and the rows of the reply they make.

    RecognisedWord      one word, with its times and how sure the model is of it
    RecognisedSegment   one stretch of speech and its words
    TranscriptRows      segments and words as OpenAI-shaped rows, and the reply they make
"""

from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from omnia_infer.engines.stt.worker.base import Recognition
    from omnia_infer.engines.stt.worker.transcription import ReplyRequest


@dataclasses.dataclass(frozen=True)
class RecognisedWord:
    word: str
    start: float
    end: float
    probability: float


@dataclasses.dataclass(frozen=True)
class RecognisedSegment:
    """What an engine does not know of it stays as it is here."""

    #: Seconds from the recording's start.
    start: float
    end: float
    text: str
    words: tuple[RecognisedWord, ...] = ()
    #: The mean natural-log probability of its tokens; None: no confidence is said.
    avg_logprob: Optional[float] = None
    #: What only a Whisper model says; ``verbose_json`` has a place for each.
    seek: int = 0
    tokens: tuple[int, ...] = ()
    temperature: float = 0.0
    compression_ratio: float = 0.0
    no_speech_prob: float = 0.0


class TranscriptRows:
    @classmethod
    def reply(cls, model_id: str, found: "Recognition", wanted: "ReplyRequest") -> Any:
        """One transcription: its text alone for ``text``, else an object; ``verbose_json`` adds
        the segments and, where they are wanted, their words."""
        if wanted.response_format == "text":
            return found.text
        reply: dict[str, Any] = {
            "text": found.text,
            "language": found.language or wanted.language,
            "confidence": cls.mean_confidence([s.avg_logprob for s in found.segments]),
            "model": model_id,
            "duration": round(wanted.seconds, 2),
        }
        if wanted.response_format == "verbose_json":
            reply = {"task": "transcribe", **reply,
                     "segments": [cls.segment(i, s) for i, s in enumerate(found.segments)]}
            if wanted.words:
                reply["words"] = [cls.word(w) for s in found.segments for w in s.words]
        return reply

    @staticmethod
    def mean_confidence(logprobs: list[Optional[float]]) -> Optional[float]:
        """Average per-segment probability (``exp(avg_logprob)``), or None with no segment that
        has one."""
        known = [value for value in logprobs if value is not None]
        if not known:
            return None
        probabilities = [min(1.0, max(0.0, math.exp(float(value)))) for value in known]
        return round(sum(probabilities) / len(probabilities), 3)

    @staticmethod
    def word(word: RecognisedWord) -> dict[str, Any]:
        """A word's row (its text without the space before it)."""
        return {
            "word": word.word.strip(),
            "start": round(word.start, 2),
            "end": round(word.end, 2),
            "probability": round(min(1.0, max(0.0, word.probability)), 3),
        }

    @classmethod
    def segment(cls, index: int, segment: RecognisedSegment) -> dict[str, Any]:
        """A segment as OpenAI's ``verbose_json`` has it, with its own mean probability added
        (None, as its ``avg_logprob``, where the model says none)."""
        logprob = segment.avg_logprob
        return {
            "id": index,
            "seek": segment.seek,
            "start": round(segment.start, 2),
            "end": round(segment.end, 2),
            "text": segment.text.strip(),
            "tokens": list(segment.tokens),
            "temperature": segment.temperature,
            "avg_logprob": None if logprob is None else round(logprob, 4),
            "compression_ratio": round(segment.compression_ratio, 3),
            "no_speech_prob": round(segment.no_speech_prob, 3),
            "confidence": cls.mean_confidence([logprob]),
        }
