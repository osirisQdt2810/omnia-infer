"""``TtsApp``: one speech request through the front, with every engine's own class behind it."""

from __future__ import annotations

import inspect
import json
import sys
import types

import pytest

from omnia_infer.engines.tts.worker.app import Synthesizer, TtsApp
from omnia_infer.engines.tts.worker.encoder import AudioEncoder
from omnia_infer.engines.tts.worker.synthesizers import KokoroWorker, PiperWorker, VietTtsWorker


@pytest.mark.parametrize("engine", [KokoroWorker, PiperWorker, VietTtsWorker])
def test_every_engine_takes_what_the_front_passes(engine):
    """The front calls ``speak(text, voice, speed=...)``, whatever is behind it."""
    inspect.signature(engine.speak).bind(None, "Hello", "a voice", speed=1.5)
    assert all(hasattr(engine, name) for name in ("load", "loaded", "speak")), Synthesizer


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
    worker = PiperWorker("voice.onnx")
    worker._voice = voice = _PiperVoice()
    app = TtsApp(worker, AudioEncoder(22050), (), "piper-x")

    def ask(**more):
        body = json.dumps({"input": "Xin chao", "response_format": "pcm", **more}).encode()
        return app.handle("POST", "/v1/audio/speech", {}, body)

    assert ask() == (200, b"\x01\x00\x02\x00", "audio/pcm")
    ask(speed=1.5, voice="default")
    ask()

    assert voice.paces == [None, pytest.approx(0.8), None]
