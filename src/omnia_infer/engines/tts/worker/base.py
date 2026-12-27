"""What a text-to-speech engine implements: load one model, then speak."""

from __future__ import annotations

import abc
from typing import ClassVar

from omnia_infer.engines.worker.base import EngineWorker
from omnia_infer.engines.worker.server import WorkerApp


class Synthesizer(EngineWorker):
    title: ClassVar[str] = "omnia-infer: speech synthesis"
    #: The voices a request may name, where the engine has a list of its own.
    voices: tuple[str, ...] = ()

    @property
    @abc.abstractmethod
    def sample_rate(self) -> int:
        """The rate of what :meth:`speak` returns, in Hz (read once the model has loaded)."""

    @abc.abstractmethod
    def speak(self, text: str, voice: str, *, speed: float) -> bytes:
        """``text`` as raw 16-bit mono samples. ``voice``: "" for the model's own; ``speed``:
        0.5 to 2, 1 as the voice speaks, for this call only.

        Raises:
            RequestError: an unknown voice, or nothing to speak.
        """

    def front(self) -> WorkerApp:
        from omnia_infer.engines.tts.worker.front import SpeechFront

        return SpeechFront(self)
