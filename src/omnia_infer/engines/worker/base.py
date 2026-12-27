"""``EngineWorker``: an engine's half that runs inside its own environment: one model, loaded once
(``NoOptions``: for a model with nothing to set).

A kind adds what its models do (``VoiceDetector.listen``) and the HTTP front that speaks for them;
an engine implements that. The command line, the load, ``/health``, the idle exit and the reply to
a bad request are :mod:`~omnia_infer.engines.worker.run`'s, once for all of them.
"""

from __future__ import annotations

import abc
import dataclasses
from pathlib import Path
from typing import Any, ClassVar

from omnia_infer.engines.worker.server import WorkerApp


@dataclasses.dataclass(frozen=True)
class NoOptions:
    """For a worker that takes none."""


class EngineWorker(abc.ABC):
    #: The engine's ``options.py``, filled on the gateway's side and read here.
    Options: ClassVar[type] = NoOptions
    #: What a shared machine's process list shows in place of the command line.
    title: ClassVar[str] = "omnia-infer"

    def __init__(self, model_id: str, model_dir: Path, options: Any = None) -> None:
        self.model_id = model_id
        #: The model's weights folder.
        self.model_dir = model_dir
        self.options = options if options is not None else self.Options()

    @property
    @abc.abstractmethod
    def loaded(self) -> bool:
        """Whether :meth:`load` has finished (``/health`` answers 200 from then on)."""

    @abc.abstractmethod
    def load(self) -> None:
        """Load the model and warm it up, once, off the serving thread."""

    @abc.abstractmethod
    def front(self) -> WorkerApp:
        """The routes this process answers: its kind's, never an engine's own."""

    def describe(self) -> str:
        """What the model's log says once it is loaded."""
        return type(self).__name__
