"""A recogniser's segments and words as the reply's rows, and their confidence.

    RecognisedWord      one word, as faster-whisper's ``Word`` carries it
    RecognisedSegment   one segment, as faster-whisper's ``Segment`` carries it; built from
                        openai-whisper's dict (mlx-whisper's) by ``from_dict``
    RecognisedInfo      the language and duration of one transcription
    TranscriptRows      segments and words as OpenAI-shaped rows, and the reply they make
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Mapping, Optional, Sequence


@dataclasses.dataclass(frozen=True)
class RecognisedWord:
    word: str
    start: float
    end: float
    probability: float


@dataclasses.dataclass(frozen=True)
class RecognisedSegment:
    """One segment with faster-whisper's ``Segment`` attributes, whichever backend made it."""

    id: int
    seek: int
    start: float
    end: float
    text: str
    tokens: tuple[int, ...]
    temperature: float
    #: None for a backend that reports no probability (sherpa-onnx, parakeet-mlx).
    avg_logprob: Optional[float]
    compression_ratio: float
    no_speech_prob: float
    words: tuple[RecognisedWord, ...] = ()

    @classmethod
    def from_dict(cls, row: Mapping[str, Any]) -> "RecognisedSegment":
        """One of openai-whisper's segment dicts (mlx-whisper returns the same); ``start``,
        ``end``, ``text`` and ``avg_logprob`` are required, the rest default to empty."""
        return cls(
            id=int(row.get("id", 0)), seek=int(row.get("seek", 0)),
            start=float(row["start"]), end=float(row["end"]), text=str(row["text"]),
            tokens=tuple(int(t) for t in row.get("tokens") or ()),
            temperature=float(row.get("temperature") or 0.0),
            avg_logprob=float(row["avg_logprob"]),
            compression_ratio=float(row.get("compression_ratio") or 0.0),
            no_speech_prob=float(row.get("no_speech_prob") or 0.0),
            words=tuple(RecognisedWord(str(w["word"]), float(w["start"]), float(w["end"]),
                                       float(w.get("probability", 0.0)))
                        for w in row.get("words") or ()))


@dataclasses.dataclass(frozen=True)
class RecognisedInfo:
    language: str
    duration: float


class TranscriptRows:
    """Turns ``Segment``/``Word``-shaped objects (faster-whisper's, or a
    :class:`RecognisedSegment`) into OpenAI-shaped rows."""

    @classmethod
    def reply(cls, model_id: str, segments: Sequence[Any], info: Any, response_format: str,
              words: bool) -> Any:
        """One transcription: its text alone for ``text``, else an object; ``verbose_json`` adds
        the segments and, with ``words``, their words."""
        text = " ".join(part for part in (str(s.text).strip() for s in segments) if part)
        if response_format == "text":
            return text
        duration = getattr(info, "duration", None)
        reply: dict[str, Any] = {
            "text": text,
            "language": getattr(info, "language", "") or "",
            "confidence": cls.mean_confidence([s.avg_logprob for s in segments]),
            "model": model_id,
            "duration": round(float(duration), 2) if duration is not None else None,
        }
        if response_format == "verbose_json":
            reply = {"task": "transcribe", **reply,
                     "segments": [cls.segment(i, s) for i, s in enumerate(segments)]}
            if words:
                reply["words"] = [cls.word(w) for s in segments for w in (s.words or ())]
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
    def word(word: Any) -> dict[str, Any]:
        """One faster-whisper ``Word`` as a reply row (its text without the leading space)."""
        return {
            "word": str(word.word).strip(),
            "start": round(float(word.start), 2),
            "end": round(float(word.end), 2),
            "probability": round(min(1.0, max(0.0, float(word.probability))), 3),
        }

    @classmethod
    def segment(cls, index: int, segment: Any) -> dict[str, Any]:
        """One faster-whisper ``Segment`` as OpenAI's ``verbose_json`` segment, with its own
        mean probability added (None, as its ``avg_logprob``, where the backend has none)."""
        raw = getattr(segment, "avg_logprob", None)
        logprob = None if raw is None else float(raw)
        return {
            "id": index,
            "seek": int(getattr(segment, "seek", 0)),
            "start": round(float(segment.start), 2),
            "end": round(float(segment.end), 2),
            "text": str(segment.text).strip(),
            "tokens": [int(t) for t in getattr(segment, "tokens", None) or ()],
            "temperature": float(getattr(segment, "temperature", 0.0) or 0.0),
            "avg_logprob": None if logprob is None else round(logprob, 4),
            "compression_ratio": round(float(getattr(segment, "compression_ratio", 0.0) or 0.0),
                                       3),
            "no_speech_prob": round(float(getattr(segment, "no_speech_prob", 0.0)), 3),
            "confidence": cls.mean_confidence([logprob]),
        }
