"""What every speaking engine is held to, over a stand-in for its own package: what a request asks
reaches the package, and its samples come back as sound."""

from __future__ import annotations

import io
import json
import sys
import types
import wave

import numpy

from omnia_infer.engines.tts.worker.base import Synthesizer

#: Two samples, as the packages give them: as numbers from -1 to 1, or as 16-bit integers.
SAMPLES, INTEGERS = numpy.array([0.5, -0.5], "float32"), b"\xff\x3f\x01\xc0"


def install(monkeypatch, name: str, **holds) -> None:
    """``name`` as a module that holds these things."""
    module = types.ModuleType(name)
    module.__dict__.update(holds)
    monkeypatch.setitem(sys.modules, name, module)


def ask(worker: Synthesizer, **asked) -> tuple[int, bytes, str]:
    return worker.api().handle("POST", "/v1/audio/speech", {}, json.dumps(asked).encode())


def speaks(worker: Synthesizer, voice: str, rate: int) -> None:
    """"Hello" is asked for twice: with no voice named, as a WAV; then with ``voice``, at one and a
    half times the pace, as raw samples."""
    status, sound, kind = ask(worker, input="Hello", response_format="wav")
    assert (status, kind) == (200, "audio/wav")
    with wave.open(io.BytesIO(sound)) as clip:
        assert (clip.getframerate(), clip.getnchannels(), clip.getsampwidth()) == (rate, 1, 2)
        assert clip.readframes(2) == INTEGERS

    raw = ask(worker, input="Hello", voice=voice, speed=1.5, response_format="pcm")
    assert raw == (200, INTEGERS, "audio/pcm")
