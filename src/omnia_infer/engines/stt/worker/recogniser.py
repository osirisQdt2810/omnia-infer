"""What a speech backend is: one ``Recogniser`` subclass per engine, registered by its name.

    RecognisedPhoneme    one phoneme a phoneme recogniser heard, with its time and probability
    Recognition          what one recognition returns: segments, info, and phonemes
    SoundScores          what a phoneme recogniser's score returns: what it heard, and each
                         candidate's score by its phonemes (1.4, D49)
    Recogniser           the ABC every backend implements: load, decode, recognise; a Whisper
                         backend also scores candidate transcripts (1.3), a phoneme one their
                         phonemes (1.4); each gives a live transcription its streamer (1.5)
    RECOGNISERS, register_recogniser
                         ``--engine`` name -> Recogniser subclass

The worker's venv holds no ``omnia_infer.core.registry`` (it copies only the workers, the client
and ``core/multipart_form.py``), so the registry here is a plain mapping with a decorator, keyed
by the engine's registry name (``tests/architecture`` ties the two).
"""

from __future__ import annotations

import abc
import argparse
import dataclasses
import json
import sys
from typing import Any, Callable, ClassVar, Mapping, Optional, TypeVar

from omnia_infer.engines.stt.worker.audio import PcmDecoder
from omnia_infer.engines.stt.worker.streaming.redecode.streamer import RedecodeStreamer
from omnia_infer.engines.stt.worker.streaming.streamer import Streamer
from omnia_infer.engines.stt.worker.transcript_rows import RecognisedInfo
from omnia_infer.engines.stt.worker.transcription import (
    CandidateScore,
    RecognitionRequest,
    RequestError,
    ScoringRequest,
)


@dataclasses.dataclass(frozen=True)
class RecognisedPhoneme:
    """One phoneme heard: its symbol in the recogniser's alphabet, where, and how sure."""

    symbol: str
    start: float
    end: float
    probability: float


@dataclasses.dataclass(frozen=True)
class Recognition:
    """One recognition: segments carrying faster-whisper's ``Segment`` attributes (theirs, or a
    :class:`~omnia_infer.engines.stt.worker.transcript_rows.RecognisedSegment`), the info, and the
    phonemes a phoneme recogniser heard (empty for a word recogniser)."""

    segments: tuple[Any, ...]
    info: RecognisedInfo | Any
    phonemes: tuple[RecognisedPhoneme, ...] = ()


@dataclasses.dataclass(frozen=True)
class SoundScores:
    """A phoneme recogniser's score of one clip (1.4, D49): the phonemes it heard (greedy, as a
    transcription hears them) and each candidate's :class:`CandidateScore` by its phonemes."""

    heard: tuple[RecognisedPhoneme, ...]
    scores: tuple[CandidateScore, ...]


class Recogniser(abc.ABC):
    """One backend running one model in a speech worker."""

    #: The engine's registry name, which ``--engine`` names (``register_recogniser`` sets it).
    name: ClassVar[str] = ""
    #: The keys this backend reads from its own ``additional_config`` table (``stt.<name>``).
    table_keys: ClassVar[frozenset[str]] = frozenset()
    #: What it hears: ``text`` (words) or ``phonemes`` (sounds, D46).
    output: ClassVar[str] = "text"
    #: Whether a request's ``prompt`` reaches decoding (Whisper's ``initial_prompt``); the
    #: worker drops it for a backend that cannot use it, and a phoneme recogniser never gets one.
    accepts_prompt: ClassVar[bool] = False
    #: Whether it scores candidate transcripts against a clip (``POST /v1/audio/score``, 1.3):
    #: a Whisper decoder, teacher-forced on each candidate (:meth:`score`), or a phoneme
    #: recogniser, each candidate's phonemes force-aligned (:meth:`score_sounds`, 1.4). The
    #: catalog's ``score`` capability says the same of a model.
    scores: ClassVar[bool] = False
    #: The live decoder ``--streaming auto`` picks (1.5, D50): ``native`` (the default: its own,
    #: where it has one) or ``redecode``, as the engine's bench measured.
    auto_streamer: ClassVar[str] = "native"

    def __init__(self, model_dir: str, tables: Mapping[str, Any] | None = None) -> None:
        self.model_dir = model_dir
        #: The model's ``additional_config``: one table per backend, each read by its owner.
        self.tables: Mapping[str, Any] = dict(tables or {})

    @classmethod
    @abc.abstractmethod
    def from_args(cls, namespace: argparse.Namespace) -> "Recogniser":
        """This backend built from the worker's command line."""

    @staticmethod
    def tables_from(namespace: argparse.Namespace) -> dict[str, Any]:
        """``--additional-config`` (a JSON object of tables) as a dict; absent: empty.

        Raises:
            SystemExit: a value that is not a JSON object (the worker cannot start).
        """
        raw = getattr(namespace, "additional_config", "") or ""
        if not raw:
            return {}
        try:
            tables = json.loads(raw)
        except ValueError as exc:
            raise SystemExit(f"--additional-config is not JSON: {exc}") from None
        if not isinstance(tables, dict):
            raise SystemExit("--additional-config must be a JSON object of tables")
        return tables

    @property
    @abc.abstractmethod
    def loaded(self) -> bool:
        """Whether :meth:`load` has finished."""

    @abc.abstractmethod
    def load(self) -> None:
        """Load the model (and warm it up) before ``/health`` says ready; raises whatever the
        backend raises when it cannot."""

    @abc.abstractmethod
    def describe(self) -> str:
        """Where and how it runs, for the "loaded on ..." line (``cpu (int8)``)."""

    def decode(self, audio: bytes) -> Any:
        """``audio`` as 16 kHz mono float32 samples (PyAV, by default).

        Raises:
            RequestError: audio it cannot decode.
        """
        return PcmDecoder.decode(audio)

    @abc.abstractmethod
    def recognise(self, samples: Any, request: RecognitionRequest) -> Recognition:
        """What was said in ``samples``, as ``request`` asks."""

    def score(self, samples: Any, request: ScoringRequest
              ) -> tuple[str, tuple[CandidateScore, ...]]:
        """``(language, scores)``: how likely each of ``request``'s candidates is as the
        transcript of ``samples`` (at most one Whisper window), in the language asked for or,
        without one, the one the model detects. Only a backend whose :attr:`scores` is True
        overrides it.

        Raises:
            RequestError: this backend cannot score.
        """
        raise RequestError(f"the {self.name} engine cannot score transcripts")

    def score_sounds(self, samples: Any, request: ScoringRequest) -> SoundScores:
        """What a phoneme recogniser hears in ``samples`` and how likely each of ``request``'s
        candidates is by its phonemes (``request.phonemes``, one tuple per candidate). Only a
        phoneme backend whose :attr:`scores` is True overrides it (1.4, D49).

        Raises:
            RequestError: this backend cannot score phonemes.
        """
        raise RequestError(f"the {self.name} engine cannot score phonemes")

    def streamer(self, choice: str = "auto", language: Optional[str] = None) -> Streamer:
        """A decoder for one live utterance (1.5, D50): ``native`` this backend's own
        (:meth:`native_streamer`), ``redecode`` the generic
        :class:`~omnia_infer.engines.stt.worker.streaming.RedecodeStreamer`, ``auto`` the one its
        bench measured faster at the same quality (:attr:`auto_streamer`). ``native`` where
        there is none says so on the model's log and redecodes."""
        wanted = self.auto_streamer if choice == "auto" else choice
        native = None if wanted == "redecode" else self.native_streamer(language)
        if native is not None:
            return native
        if choice == "native":
            print(f"[{self.name}] has no native streamer; streaming by decoding again",
                  file=sys.stderr, flush=True)
        return RedecodeStreamer(self, language=language)

    def native_streamer(self, language: Optional[str] = None) -> Optional[Streamer]:
        """A streamer that carries the model's state from chunk to chunk; None (the default)
        where the engine has none."""
        return None

    @property
    def word_timestamps(self) -> bool:
        """Whether its segments carry word timings (a ``verbose_json`` reply then has
        ``words``); True unless a backend has none."""
        return True

    @property
    def inventory(self) -> str:
        """The alphabet a phoneme recogniser hears in (``espeak-ipa``); "" for a word one."""
        return ""

    def own_table(self) -> Mapping[str, Any]:
        """This backend's own ``additional_config`` table (``stt.<name>``); every unknown key in
        it is warned about on the model's log, and ignored."""
        table = self.tables.get(f"stt.{self.name}") or {}
        if not isinstance(table, Mapping):
            print(f"[{self.name}] additional_config 'stt.{self.name}' is not a table; ignored",
                  file=sys.stderr, flush=True)
            return {}
        unknown = sorted(set(table) - self.table_keys)
        if unknown:
            print(f"[{self.name}] unknown additional_config keys ignored: {', '.join(unknown)}",
                  file=sys.stderr, flush=True)
        return {key: value for key, value in table.items() if key in self.table_keys}


T = TypeVar("T", bound=type[Recogniser])

#: ``--engine`` -> the recogniser it runs.
RECOGNISERS: dict[str, type[Recogniser]] = {}


def register_recogniser(name: str) -> Callable[[T], T]:
    """Class decorator: make the recogniser available as ``--engine name``.

    Raises:
        ValueError: ``name`` is already taken by another class.
    """

    def decorate(cls: T) -> T:
        existing = RECOGNISERS.get(name)
        if existing is not None and existing is not cls:
            raise ValueError(f"recogniser {name!r} is already registered by {existing!r}")
        cls.name = name
        RECOGNISERS[name] = cls
        return cls

    return decorate
