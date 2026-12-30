"""The api every synthesizer has: a request reaches the engine as it was asked."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from omnia_infer.engines.tts.worker.base import Synthesizer
from omnia_infer.engines.worker.server import RequestError
from tests.engines.tts.speaking import ask


class Echo(Synthesizer):
    """Remembers what it was asked to say."""

    sample_rate, voices = 16000, ("a", "b")
    asked: tuple = ()

    def load(self) -> None: ...

    def speak(self, text, voice, *, speed):
        self.asked = (text, voice, speed)
        return b"\0\0" * 160


def test_a_request_reaches_the_engine_and_comes_back_as_audio():
    echo = Echo("m", Path("."))
    status, audio, kind = ask(echo, input="hello", voice="a", speed=9, response_format="wav")
    assert (status, kind) == (200, "audio/wav") and echo.asked == ("hello", "a", 2.0)
    assert int.from_bytes(audio[24:28], "little") == 16000
    with pytest.raises(RequestError, match="non-empty"):
        ask(echo, input=" ")


def test_a_format_nobody_makes_is_a_bad_request_and_nothing_is_spoken(monkeypatch):
    echo = Echo("m", Path("."))
    with pytest.raises(RequestError, match="unsupported response_format 'midi'"):
        ask(echo, input="hello", voice="a", response_format="midi")
    monkeypatch.setitem(sys.modules, "av", None)  # an engine whose lock leaves PyAV out
    with pytest.raises(RequestError, match="ask for 'wav'"):
        ask(echo, input="hello", voice="a", response_format="mp3")
    assert echo.asked == ()
