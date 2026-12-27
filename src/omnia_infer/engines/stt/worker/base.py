"""What a speech recogniser implements: load one model, then say what a recording says.

    SpeechSettings  what each is started with, beside its engine's options
    Recognition     what one recognition gives: segments, and what is known of the whole
    Scores          what a score gives: a row a candidate, and what else the reply says
    Recogniser      the class an engine extends. Some do more: a Whisper model scores candidate
                    transcripts (1.3), a sounds model does it by their sounds (1.4), and an
                    engine may have a live decoder of its own (1.5)
"""

from __future__ import annotations

import abc
import dataclasses
from typing import Any, ClassVar, Mapping, Optional

from omnia_infer.engines.stt.worker.audio import PcmDecoder
from omnia_infer.engines.stt.worker.streaming.base import Streamer
from omnia_infer.engines.stt.worker.transcript_rows import RecognisedInfo, TranscriptRows
from omnia_infer.engines.stt.worker.transcription import (
    CandidateScore,
    RecognitionRequest,
    ReplyRequest,
    ScoringRequest,
)
from omnia_infer.engines.worker.base import EngineWorker
from omnia_infer.engines.worker.server import WorkerApi


@dataclasses.dataclass(frozen=True)
class SpeechSettings:
    """An engine's ``Settings`` is this and its own ``Options``."""

    #: The spoken language, of a model that speaks one; "" where the request says, or the model
    #: detects it.
    language: str = ""
    #: How a live transcription is decoded (``OMNIA_INFER_STT_STREAMING``): "native", "redecode"
    #: or "auto", :attr:`Recogniser.auto_streamer`.
    streaming: str = "auto"


@dataclasses.dataclass(frozen=True)
class Recognition:
    """Segments carrying faster-whisper's ``Segment`` attributes (theirs, or a
    :class:`~omnia_infer.engines.stt.worker.transcript_rows.RecognisedSegment`), and the info."""

    segments: tuple[Any, ...]
    info: RecognisedInfo | Any


@dataclasses.dataclass(frozen=True)
class Scores:
    """How likely each candidate is, in the order asked, in ``language`` (the one asked for, or the
    one the model detected); ``more``: the reply's other keys."""

    language: str
    rows: tuple[CandidateScore, ...]
    more: Mapping[str, Any] = dataclasses.field(default_factory=dict)


class Recogniser(EngineWorker):
    title: ClassVar[str] = "omnia-infer: speech"
    Settings: ClassVar[type] = SpeechSettings
    #: What it hears: "words", or "sounds" (D46), of which no live transcription is made.
    hears: ClassVar[str] = "words"
    #: Whether a request's ``prompt`` reaches decoding (Whisper's ``initial_prompt``); it is
    #: dropped for one that cannot use it, and a model of sounds never gets one.
    accepts_prompt: ClassVar[bool] = False
    #: Whether it has a :meth:`score` (the catalog's ``score`` capability says it of a model).
    scores: ClassVar[bool] = False
    #: What "auto" decodes a live transcription with (D50): "native" (its own, where it has one) or
    #: "redecode", as the engine's bench measured.
    auto_streamer: ClassVar[str] = "native"

    def language_for(self, asked: str) -> Optional[str]:
        """The language to decode in: the one the model speaks, where that is one (its option, or
        an id that ends in ``.en``), else the one ``asked`` for; None lets the model detect it."""
        own = self.settings.language or ("en" if self.model_id.endswith(".en") else "")
        return own or asked or None

    def decode(self, audio: bytes) -> Any:
        """``audio`` as 16 kHz mono float32 samples.

        Raises:
            RequestError: audio it cannot decode.
        """
        return PcmDecoder.decode(audio)

    @abc.abstractmethod
    def recognise(self, samples: Any, request: RecognitionRequest) -> Recognition:
        """What is said in ``samples``, as ``request`` asks."""

    def reply(self, found: Recognition, wanted: ReplyRequest) -> Any:
        """``found`` as the client gets it: a string for ``text``, else an object."""
        return TranscriptRows.reply(self.model_id, found.segments, found.info,
                                    wanted.response_format, wanted.words)

    def score(self, samples: Any, request: ScoringRequest) -> Scores:
        """How likely each of ``request``'s candidates is as the transcript of ``samples`` (at most
        one Whisper window). Asked only where :attr:`scores` is true."""
        raise NotImplementedError

    def native_streamer(self, language: Optional[str] = None) -> Optional[Streamer]:
        """A decoder that carries the model's state from chunk to chunk; None where the engine has
        none."""
        return None

    @property
    def word_timestamps(self) -> bool:
        """Whether its segments carry word timings (a ``verbose_json`` reply then has ``words``)."""
        return True

    def api(self) -> WorkerApi:
        from omnia_infer.engines.stt.worker.api import TranscriptionApi

        return TranscriptionApi(self)
