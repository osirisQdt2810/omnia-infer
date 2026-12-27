"""``EngineWorker``: an engine's half that runs inside its own environment: one model, loaded once
(``NoSettings``: for one that needs to know nothing else).

A kind adds what its models do (``VoiceDetector.listen``) and the routes that ask for it
(``VoiceActivityApi``); an engine does what they ask. The command line, the load, ``/health``, the
idle exit and the reply to a bad request are :mod:`~omnia_infer.engines.worker.run`'s, once for all
of them.
"""

from __future__ import annotations

import abc
import dataclasses
from pathlib import Path
from typing import Any, ClassVar

from omnia_infer.engines.worker.server import WorkerApi


@dataclasses.dataclass(frozen=True)
class NoSettings:
    """For a worker that needs to know nothing but its model."""


class EngineWorker(abc.ABC):
    #: What it is started with: the engine's ``Options``, or a dataclass beside this class that
    #: extends them with what the gateway's half fills in (``worker_settings``).
    Settings: ClassVar[type] = NoSettings
    #: What a shared machine's process list shows in place of the command line.
    title: ClassVar[str] = "omnia-infer"

    def __init__(self, model_id: str, model_dir: Path, settings: Any = None) -> None:
        self.model_id = model_id
        #: The model's weights folder.
        self.model_dir = model_dir
        self.settings = settings if settings is not None else self.Settings()

    @property
    @abc.abstractmethod
    def loaded(self) -> bool:
        """Whether :meth:`load` has finished (``/health`` answers 200 from then on)."""

    @abc.abstractmethod
    def load(self) -> None:
        """Load the model and warm it up, once, off the serving thread."""

    @abc.abstractmethod
    def api(self) -> WorkerApi:
        """The routes this process answers: its kind's, never an engine's own."""

    def describe(self) -> str:
        """What the model's log says once it is loaded."""
        return type(self).__name__
