"""Every synthesizer behind the one front: a request reaches the engine as it was asked."""

from __future__ import annotations

import inspect
import json
import sys
import types
from pathlib import Path

import pytest

from omnia_infer.engines.registry import ENGINES
from omnia_infer.engines.tts.backends.piper.worker.synthesizer import PiperSynthesizer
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
    assert cls.Options.__name__ == ENGINES.get(name).Options.__name__
    inspect.signature(cls.speak).bind(None, "Hello", "a voice", speed=1.5)


class _PiperVoice:
    """Piper's own voice, as far as the worker asks it."""

    config = types.SimpleNamespace(sample_rate=22050, length_scale=1.2)

    def __init__(self):
        self.paces = []

    def synthesize(self, text, syn_config=None):
        self.paces.append(getattr(syn_config, "length_scale", None))
        yield types.SimpleNamespace(audio_int16_bytes=b"\x01\x00")
        yield types.SimpleNamespace(audio_int16_bytes=b"\x02\x00")


def test_piper_speaks_through_the_front_and_a_speed_is_for_one_request(monkeypatch):
    config = types.SimpleNamespace(SynthesisConfig=lambda **kw: types.SimpleNamespace(**kw))
    monkeypatch.setitem(sys.modules, "piper", types.SimpleNamespace(config=config))
    monkeypatch.setitem(sys.modules, "piper.config", config)
    piper = PiperSynthesizer("piper-x", Path("."))
    piper._voice = voice = _PiperVoice()
    front = piper.front()

    ask = {"input": "Xin chao", "response_format": "pcm"}
    assert _speech(front, **ask) == (200, b"\x01\x00\x02\x00", "audio/pcm")
    _speech(front, **ask, speed=1.5, voice="default")
    _speech(front, **ask)

    assert voice.paces == [None, pytest.approx(0.8), None]
