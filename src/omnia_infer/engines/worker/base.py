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
    """One model in one process, loaded once.

    What the process does while it loads, and says of it, is
    :mod:`~omnia_infer.engines.worker.run`'s."""

    #: What it is started with: the engine's ``Options``, or a dataclass beside this class that
    #: extends them with what the gateway's half fills in (``worker_settings``).
    Settings: ClassVar[type] = NoSettings
    #: What a shared machine's process list shows in place of the command line.
    title: ClassVar[str] = "omnia-infer"
    #: Set once :meth:`load` is through: no request reaches it before, ``/health`` says 503.
    loaded = False

    def __init__(self, model_id: str, model_dir: Path, settings: Any = None) -> None:
        self.model_id = model_id
        #: The model's weights folder.
        self.model_dir = model_dir
        self.settings = settings if settings is not None else self.Settings()

    @abc.abstractmethod
    def load(self) -> None:
        """Load the model and warm it up, once, off the serving thread."""

    def file(self, name: str) -> Path:
        """The model's file ``name``.

        Raises:
            FileNotFoundError: it is not in the model's folder.
        """
        file = self.model_dir / name
        if not file.is_file():
            raise FileNotFoundError(f"{name} is not in {self.model_dir}: it should have been "
                                    "fetched before this model was started")
        return file

    @abc.abstractmethod
    def api(self) -> WorkerApi:
        """The routes this process answers: its kind's, never an engine's own."""

    def describe(self) -> str:
        """What the model's log says once it is loaded: its engine's name, or more."""
        return type(self).__module__.partition(".backends.")[2].partition(".")[0]
