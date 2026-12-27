"""Piper speaks with the one voice it is, at its own pace, and loads it with espeak-ng's data on the
short path."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from omnia_infer.engines.tts.backends.piper.worker.synthesizer import PiperSynthesizer
from omnia_infer.engines.worker.assets.espeak import EspeakDataPath
from tests.engines.conftest import long_data_dir as _long_data_dir
from tests.engines.tts.speaking import INTEGERS, install, speaks


def test_it_speaks_whatever_voice_is_named_at_its_own_pace(tmp_path, monkeypatch):
    said = []

    class PiperVoice:
        config = types.SimpleNamespace(sample_rate=16000, length_scale=1.2)

        @classmethod
        def load(cls, path, espeak_data_dir):
            assert Path(path) == tmp_path / "x.onnx"
            return cls()

        def synthesize(self, text, syn_config=None):
            said.append((text, getattr(syn_config, "length_scale", 1.2)))
            for at in (0, 2):  # in two pieces
                yield types.SimpleNamespace(audio_int16_bytes=INTEGERS[at:at + 2])

    (tmp_path / "x.onnx").write_bytes(b"onnx")
    (tmp_path / "espeak").mkdir()
    install(monkeypatch, "piper", PiperVoice=PiperVoice)
    install(monkeypatch, "piper.config", SynthesisConfig=lambda **kw: types.SimpleNamespace(**kw))
    install(monkeypatch, "piper.phonemize_espeak", ESPEAK_DATA_DIR=tmp_path / "espeak")
    worker = PiperSynthesizer("piper-x", tmp_path)
    worker.load()

    speaks(worker, voice="any", rate=16000)
    assert said == [("Hello", 1.2), ("Hello", pytest.approx(0.8))]
    assert worker.describe() == "piper"  # what the log says is loaded: the engine


def test_piper_loads_its_voice_with_the_short_path(tmp_path, monkeypatch, default_root):
    data = _long_data_dir(tmp_path)
    loaded = {}

    class FakeVoice:
        @staticmethod
        def load(model_path, **kwargs):
            loaded.update(kwargs, model_path=model_path)
            return FakeVoice()

    monkeypatch.setitem(sys.modules, "piper", types.SimpleNamespace(PiperVoice=FakeVoice))
    monkeypatch.setitem(sys.modules, "piper.phonemize_espeak",
                        types.SimpleNamespace(ESPEAK_DATA_DIR=data))
    voice = tmp_path / "voice.onnx"
    voice.write_bytes(b"onnx")

    PiperSynthesizer("piper-voice", tmp_path).load()

    assert len(str(loaded["espeak_data_dir"])) < EspeakDataPath.MAX_CHARS
    assert (Path(loaded["espeak_data_dir"]) / "phontab").read_bytes() == b"phonemes"
