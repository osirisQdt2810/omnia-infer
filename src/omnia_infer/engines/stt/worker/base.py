"""What a speech recogniser implements: load one model, then say what a recording says.

    SpeechSettings  what each is started with, beside its engine's own options
    Recognition     what was heard: segments, and the language where the model says it
    Scores          what a score gives: a row a candidate, and what else the reply says
    Recogniser      the class an engine extends, or one of the two that extend it for a family:
                    ``whisper/`` (Whisper models), ``pieces/`` (models that take short clips)
"""

from __future__ import annotations

import abc
import dataclasses
from typing import Any, ClassVar, Mapping, Optional

from omnia_infer.engines.stt.options import SpeechToTextOptions
from omnia_infer.engines.stt.worker.audio import PcmDecoder
from omnia_infer.engines.stt.worker.streaming.base import Streamer
from omnia_infer.engines.stt.worker.transcript_rows import RecognisedSegment, TranscriptRows
from omnia_infer.engines.stt.worker.transcription import (
    CandidateScore,
    RecognitionRequest,
    ReplyRequest,
    ScoringRequest,
)
from omnia_infer.engines.worker.base import EngineWorker
from omnia_infer.engines.worker.server import RequestError, WorkerApi


@dataclasses.dataclass(frozen=True)
class SpeechSettings(SpeechToTextOptions):
    """An engine's ``Settings`` is this and its own ``Options``."""

    #: How a live transcription is decoded (``OMNIA_INFER_STT_STREAMING``): "native", "redecode"
    #: or "auto", :attr:`Recogniser.auto_streamer`.
    streaming: str = "auto"


@dataclasses.dataclass(frozen=True)
class Recognition:
    segments: tuple[RecognisedSegment, ...] = ()
    #: The language the model heard; "" where it does not say.
    language: str = ""

    @property
    def text(self) -> str:
        """All that was said."""
        return " ".join(said for said in (s.text.strip() for s in self.segments) if said)


@dataclasses.dataclass(frozen=True)
class Scores:
    """How likely each candidate is, in the order asked, in ``language`` (the one asked for, or the
    one the model detected); ``more``: the reply's other keys."""

    language: str
    rows: tuple[CandidateScore, ...]
    more: Mapping[str, Any] = dataclasses.field(default_factory=dict)


class Recogniser(EngineWorker):
    """Decodes a recording or a live stream, and writes the reply in the format asked for."""

    title: ClassVar[str] = "omnia-infer: speech"
    Settings: ClassVar[type] = SpeechSettings
    #: What it hears: "words", or "sounds" (D46), of which no live transcription is made.
    hears: ClassVar[str] = "words"
    #: Whether a request's ``prompt`` reaches decoding; it is dropped for one that cannot use it,
    #: and a model of sounds never gets one.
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
        try:
            return self.samples_of(audio)
        except ImportError:  # our environment is at fault, not the file
            raise
        except Exception as exc:  # noqa: BLE001 - a decoder raises many kinds for a bad file
            raise RequestError(f"the file is not audio this server can decode: {exc}") from None

    def samples_of(self, audio: bytes) -> Any:
        """:meth:`decode`'s work, for an engine whose library has a decoder of its own."""
        return PcmDecoder.decode(audio)

    @abc.abstractmethod
    def recognise(self, samples: Any, request: RecognitionRequest) -> Recognition:
        """What is said in ``samples``, as ``request`` asks."""

    def reply(self, found: Recognition, wanted: ReplyRequest) -> Any:
        """``found`` as the client gets it: a string for ``text``, else an object."""
        return TranscriptRows.reply(self.model_id, found, wanted)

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
