"""The front every synthesizer has: a request reaches the engine as it was asked."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import pytest

from omnia_infer.engines.registry import ENGINES
from omnia_infer.engines.tts.worker.base import Synthesizer
from omnia_infer.engines.worker.run import worker_class
from omnia_infer.engines.worker.server import RequestError

SPEECH = sorted(name for name, engine in ENGINES.items() if engine.kind.value == "tts")


class Echo(Synthesizer):
    """Remembers what it was asked to say."""

    loaded, sample_rate, voices = True, 16000, ("a", "b")
    asked: tuple = ()

    def load(self) -> None: ...

    def speak(self, text, voice, *, speed):
        self.asked = (text, voice, speed)
        return b"\0\0" * 160


def _speech(front, **request):
    return front.handle("POST", "/v1/audio/speech", {}, json.dumps(request).encode())


def test_a_request_reaches_the_engine_and_comes_back_as_audio():
    echo = Echo("m", Path("."))
    status, audio, kind = _speech(echo.front(), input="hello", voice="a", speed=9,
                                  response_format="wav")
    assert (status, kind) == (200, "audio/wav") and echo.asked == ("hello", "a", 2.0)
    assert int.from_bytes(audio[24:28], "little") == 16000
    with pytest.raises(RequestError, match="non-empty"):
        _speech(echo.front(), input=" ")


@pytest.mark.parametrize("name", SPEECH)
def test_every_speech_engine_s_worker_is_a_synthesizer_with_nothing_left_abstract(name):
    cls = worker_class(ENGINES.get(name).worker_path())
    assert issubclass(cls, Synthesizer) and not cls.__abstractmethods__
    inspect.signature(cls.speak).bind(None, "Hello", "a voice", speed=1.5)
