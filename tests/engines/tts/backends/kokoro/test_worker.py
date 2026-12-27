"""Kokoro's phonemizer reads espeak-ng's data through the short path; a request that names no
voice gets the model's own."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from omnia_infer.engines.tts.backends.kokoro.options import KokoroOptions
from omnia_infer.engines.tts.backends.kokoro.worker.synthesizer import KokoroSynthesizer
from omnia_infer.engines.worker.assets.espeak import EspeakDataPath
from omnia_infer.engines.worker.assets.pinned_files import PinnedFiles
from omnia_infer.engines.worker.server import RequestError
from tests.engines.conftest import long_data_dir as _long_data_dir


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


def test_a_request_that_names_no_voice_gets_the_model_s_own(tmp_path, monkeypatch):
    spoken = []
    worker = KokoroSynthesizer("kokoro-82m", tmp_path, KokoroOptions(voice="bf_emma"))
    monkeypatch.setattr(PinnedFiles, "verify", lambda files, pins: None)
    monkeypatch.setattr(worker, "_infer", lambda text, voice, accent, speed, device:
                        spoken.append((Path(voice).stem, accent)) or b"pcm")

    assert worker.speak("Hello", "", speed=1.0) == b"pcm"
    worker.speak("Hello", "af_bella", speed=1.0)

    assert spoken == [("bf_emma", "b"), ("af_bella", "a")]
    with pytest.raises(RequestError, match="unknown Kokoro voice 'nobody'"):
        worker.speak("Hello", "nobody", speed=1.0)
