"""Kokoro speaks with each of its voices, checked by its pin before it is read; its phonemizer reads
espeak-ng's data through the short path."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from omnia_infer.engines.tts.backends.kokoro.options import KokoroOptions
from omnia_infer.engines.tts.backends.kokoro.worker.pins import MODEL_FILES
from omnia_infer.engines.tts.backends.kokoro.worker.synthesizer import KokoroSynthesizer
from omnia_infer.engines.worker.assets.espeak import EspeakDataPath
from omnia_infer.engines.worker.assets.pinned_files import PinnedFiles
from omnia_infer.engines.worker.server import RequestError
from tests.engines.conftest import long_data_dir as _long_data_dir
from tests.engines.tts.speaking import SAMPLES, ask, install, speaks


def test_kokoro_points_phonemizer_at_the_short_path(tmp_path, monkeypatch, default_root):
    data = _long_data_dir(tmp_path)
    seen = []
    wrapper = types.SimpleNamespace(set_data_path=seen.append)
    modules = {
        "espeakng_loader": types.SimpleNamespace(get_data_path=lambda: str(data)),
        "misaki": types.ModuleType("misaki"), "misaki.espeak": types.ModuleType("misaki.espeak"),
        "phonemizer": types.ModuleType("phonemizer"),
        "phonemizer.backend": types.ModuleType("phonemizer.backend"),
        "phonemizer.backend.espeak": types.ModuleType("phonemizer.backend.espeak"),
        "phonemizer.backend.espeak.wrapper": types.SimpleNamespace(EspeakWrapper=wrapper),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    KokoroSynthesizer.shorten_espeak_data()

    assert len(seen) == 1 and len(seen[0]) < EspeakDataPath.MAX_CHARS
    assert (Path(seen[0]) / "phontab").read_bytes() == b"phonemes"


def test_it_speaks_with_the_voice_named_in_that_voice_s_accent(tmp_path, monkeypatch):
    said, checked = [], []

    class KModel:
        def __init__(self, **files):
            pass

        def to(self, device):
            self.device = device
            return self

        def eval(self):
            return self

    class KPipeline:
        def __init__(self, lang_code, **_kw):
            self.accent = lang_code

        def __call__(self, text, voice, speed, model):
            said.append((text, Path(voice).name, self.accent, model.device, speed))
            tensor = types.SimpleNamespace(numpy=lambda: SAMPLES)
            tensor.detach = tensor.cpu = lambda: tensor
            yield types.SimpleNamespace(audio=None)
            yield types.SimpleNamespace(audio=tensor)

    install(monkeypatch, "kokoro", KModel=KModel, KPipeline=KPipeline)
    install(monkeypatch, "torch", cuda=types.SimpleNamespace(is_available=lambda: True))
    monkeypatch.setattr(PinnedFiles, "verify", lambda files, pins: checked.extend(pins))
    monkeypatch.setattr(KokoroSynthesizer, "shorten_espeak_data", staticmethod(lambda: None))
    worker = KokoroSynthesizer("kokoro-82m", tmp_path, KokoroOptions(voice="af_heart"))
    worker.load()

    speaks(worker, voice="bf_emma", rate=24000)
    assert said == [("Hello", "af_heart.pt", "a", "cuda", 1.0),
                    ("Hello", "bf_emma.pt", "b", "cuda", 1.5)]
    assert checked == [*MODEL_FILES, "af_heart.pt", "bf_emma.pt"]
    with pytest.raises(RequestError, match="unknown voice 'nobody'"):
        ask(worker, input="Hello", voice="nobody")
