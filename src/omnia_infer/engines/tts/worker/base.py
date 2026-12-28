"""What a text-to-speech engine implements: load one model, then speak."""

from __future__ import annotations

import abc
from typing import Any, ClassVar, Sequence

from omnia_infer.engines.tts.options import TextToSpeechOptions
from omnia_infer.engines.worker.base import EngineWorker
from omnia_infer.engines.worker.server import RequestError, WorkerApi


class Synthesizer(EngineWorker):
    """Finds the voice asked for, and makes a sound file of the samples an engine speaks."""

    title: ClassVar[str] = "omnia-infer: speech synthesis"
    Settings: ClassVar[type] = TextToSpeechOptions
    #: The voices a request may name; none: the model is one voice, and a request's says nothing.
    voices: tuple[str, ...] = ()

    @property
    @abc.abstractmethod
    def sample_rate(self) -> int:
        """The rate of what :meth:`speak` returns, in Hz (read once the model has loaded)."""

    @abc.abstractmethod
    def speak(self, text: str, voice: str, *, speed: float) -> bytes:
        """``text`` as raw 16-bit mono samples. ``voice``: what :meth:`voice_for` gave; ``speed``:
        0.5 to 2, 1 as the voice speaks, for this call only.

        Raises:
            RequestError: nothing to speak.
        """

    def voice_for(self, asked: str) -> str:
        """The voice a request is spoken with: the one it names, else the model's own (its option
        ``voice``).

        Raises:
            RequestError: a voice the model does not have.
        """
        voice = asked or self.settings.voice
        if self.voices and voice not in self.voices:
            raise RequestError(f"unknown voice {voice!r}")
        return voice

    @staticmethod
    def pcm16(chunks: Sequence[Any]) -> bytes:
        """``chunks`` of samples, numbers from -1 to 1, one after the other as :meth:`speak`
        returns them.

        Raises:
            RequestError: there are none: the text held nothing to speak.
        """
        import numpy

        if not chunks:
            raise RequestError("nothing to speak in this text")
        samples = numpy.clip(numpy.concatenate(chunks), -1.0, 1.0)
        return bytes((samples * 32767.0).astype("<i2").tobytes())

    def api(self) -> WorkerApi:
        from omnia_infer.engines.tts.worker.api import SpeechApi

        return SpeechApi(self)
