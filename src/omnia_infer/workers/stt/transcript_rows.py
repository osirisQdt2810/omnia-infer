"""faster-whisper's segments and words as the reply's rows, and their confidence."""

from __future__ import annotations

import math
from typing import Any, Optional


class TranscriptRows:
    """Turns faster-whisper's ``Segment`` and ``Word`` objects into OpenAI-shaped rows."""

    @staticmethod
    def mean_confidence(logprobs: list[float]) -> Optional[float]:
        """Average per-segment probability (``exp(avg_logprob)``), or None with no segments."""
        if not logprobs:
            return None
        probabilities = [min(1.0, max(0.0, math.exp(value))) for value in logprobs]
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
        mean probability added."""
        logprob = float(segment.avg_logprob)
        return {
            "id": index,
            "seek": int(getattr(segment, "seek", 0)),
            "start": round(float(segment.start), 2),
            "end": round(float(segment.end), 2),
            "text": str(segment.text).strip(),
            "tokens": [int(t) for t in getattr(segment, "tokens", None) or ()],
            "temperature": float(getattr(segment, "temperature", 0.0) or 0.0),
            "avg_logprob": round(logprob, 4),
            "compression_ratio": round(float(getattr(segment, "compression_ratio", 0.0) or 0.0),
                                       3),
            "no_speech_prob": round(float(getattr(segment, "no_speech_prob", 0.0)), 3),
            "confidence": cls.mean_confidence([logprob]),
        }
