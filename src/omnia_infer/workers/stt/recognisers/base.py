"""What a speech backend is: one ``Recogniser`` subclass per engine, registered by its name.

    Recognition          what one recognition returns: segments, info (and, later, phonemes)
    Recogniser           the ABC every backend implements: load, decode, recognise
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
from typing import Any, Callable, ClassVar, Mapping, TypeVar

from omnia_infer.workers.stt.audio import PcmDecoder
from omnia_infer.workers.stt.transcript_rows import RecognisedInfo
from omnia_infer.workers.stt.transcription import RecognitionRequest


@dataclasses.dataclass(frozen=True)
class Recognition:
    """One recognition: segments carrying faster-whisper's ``Segment`` attributes (theirs, or a
    :class:`~omnia_infer.workers.stt.transcript_rows.RecognisedSegment`), and the info."""

    segments: tuple[Any, ...]
    info: RecognisedInfo | Any


class Recogniser(abc.ABC):
    """One backend running one model in a speech worker."""

    #: The engine's registry name, which ``--engine`` names (``register_recogniser`` sets it).
    name: ClassVar[str] = ""
    #: The keys this backend reads from its own ``additional_config`` table (``stt.<name>``).
    table_keys: ClassVar[frozenset[str]] = frozenset()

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
