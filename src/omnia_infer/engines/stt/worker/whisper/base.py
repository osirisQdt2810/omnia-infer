"""``WhisperRecogniser``: what an engine extends that runs a Whisper model."""

from __future__ import annotations

import abc
from typing import Any, ClassVar, Mapping, Sequence

from omnia_infer.engines.stt.worker.base import Recogniser, Scores
from omnia_infer.engines.stt.worker.transcript_rows import RecognisedSegment, RecognisedWord
from omnia_infer.engines.stt.worker.transcription import CandidateScore, ScoringRequest


class WhisperRecogniser(Recogniser):
    """Whisper's segments, prompts, and scores of candidate transcripts.

    To score them (1.3) the clip is encoded once, and the decoder is made to write each candidate:
    how likely it found each token, given the sound and the tokens before it, is the score."""

    accepts_prompt: ClassVar[bool] = True
    scores: ClassVar[bool] = True

    @staticmethod
    def segment(row: Mapping[str, Any]) -> RecognisedSegment:
        """``row``: a segment as openai-whisper names its parts, which every library kept."""
        return RecognisedSegment(
            start=float(row["start"]), end=float(row["end"]), text=str(row["text"]),
            words=tuple(RecognisedWord(str(w["word"]), float(w["start"]), float(w["end"]),
                                       float(w.get("probability", 0.0)))
                        for w in row.get("words") or ()),
            avg_logprob=float(row["avg_logprob"]), seek=int(row.get("seek", 0)),
            tokens=tuple(int(t) for t in row.get("tokens") or ()),
            temperature=float(row.get("temperature") or 0.0),
            compression_ratio=float(row.get("compression_ratio") or 0.0),
            no_speech_prob=float(row.get("no_speech_prob") or 0.0))

    def score(self, samples: Any, request: ScoringRequest) -> Scores:
        clip = self.encode(samples)
        language = request.language or (self.detect(clip) if self.multilingual else "en")
        # Whisper writes a transcript's first word after a space: score it as it would.
        return Scores(language, tuple(
            CandidateScore.of(text, self.probabilities(clip, language, " " + text))
            for text in request.candidates))

    @property
    @abc.abstractmethod
    def multilingual(self) -> bool:
        """Whether the model speaks more than English."""

    @abc.abstractmethod
    def encode(self, samples: Any) -> Any:
        """What its encoder makes of ``samples``, one window at most."""

    @abc.abstractmethod
    def detect(self, clip: Any) -> str:
        """The language spoken in ``clip``, which :meth:`encode` gave (``en``, ``vi``)."""

    @abc.abstractmethod
    def probabilities(self, clip: Any, language: str, text: str) -> Sequence[float]:
        """How likely the decoder finds each token of ``text``, made to write it."""
