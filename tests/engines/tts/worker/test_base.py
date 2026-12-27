"""``Synthesizer``: the voice a request gets, and samples as sound."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy
import pytest

from omnia_infer.engines.registry import ENGINES
from omnia_infer.engines.tts.options import TextToSpeechOptions
from omnia_infer.engines.tts.worker.base import Synthesizer
from omnia_infer.engines.worker.run import worker_class
from omnia_infer.engines.worker.server import RequestError
from tests.engines.tts.speaking import INTEGERS, SAMPLES

SPEECH = sorted(name for name, engine in ENGINES.items() if engine.kind.value == "tts")


@pytest.mark.parametrize("name", SPEECH)
def test_every_speech_engine_s_worker_is_a_synthesizer_with_nothing_left_abstract(name):
    cls = worker_class(ENGINES.get(name).worker_path())
    assert issubclass(cls, Synthesizer) and not cls.__abstractmethods__
    assert issubclass(cls.Settings, TextToSpeechOptions)
    inspect.signature(cls.speak).bind(None, "Hello", "a voice", speed=1.5)


class _Speaker(Synthesizer):
    sample_rate = 16000

    def load(self) -> None: ...

    def speak(self, text, voice, *, speed) -> bytes: ...


def _speaker(*voices: str) -> _Speaker:
    speaker = _Speaker("m", Path("."), TextToSpeechOptions(voice="ann"))
    speaker.voices = voices
    return speaker


def test_a_request_gets_the_voice_it_names_else_the_model_s_own():
    speaker = _speaker("ann", "bob")
    assert (speaker.voice_for("bob"), speaker.voice_for("")) == ("bob", "ann")
    with pytest.raises(RequestError, match="unknown voice 'nobody'"):
        speaker.voice_for("nobody")


def test_a_model_of_one_voice_takes_any_name():
    assert _speaker().voice_for("anybody") == "anybody"


def test_samples_are_joined_and_held_to_what_sixteen_bits_can_say():
    assert Synthesizer.pcm16([SAMPLES[:1], SAMPLES[1:]]) == INTEGERS
    assert Synthesizer.pcm16([numpy.array([2.0, -2.0], "float32")]) == b"\xff\x7f\x01\x80"
    with pytest.raises(RequestError, match="nothing to speak in this text"):
        Synthesizer.pcm16([])
