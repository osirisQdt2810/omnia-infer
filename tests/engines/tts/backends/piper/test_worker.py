"""Piper loads its voice with espeak-ng's data on the short path."""

from __future__ import annotations

import sys
import types
from pathlib import Path

from omnia_infer.engines.tts.backends.piper.worker.synthesizer import PiperSynthesizer
from omnia_infer.engines.worker.assets.espeak import EspeakDataPath
from tests.engines.conftest import long_data_dir as _long_data_dir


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
