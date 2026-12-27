"""viet-tts speaks with the voice named, else with its own."""

from __future__ import annotations

from pathlib import Path

from omnia_infer.engines.tts.backends.viet_tts.worker.synthesizer import VietTtsSynthesizer
from tests.engines.tts.speaking import SAMPLES, install, speaks


def test_it_speaks_with_the_voice_named(tmp_path, monkeypatch):
    said = []

    class TTS:
        def __init__(self, model_dir):
            assert Path(model_dir) == tmp_path

        def tts(self, text, voice, speed):
            said.append((text, voice, speed))
            return SAMPLES

    install(monkeypatch, "viettts")
    install(monkeypatch, "viettts.tts", TTS=TTS)
    worker = VietTtsSynthesizer("viet-tts", tmp_path)
    worker.load()

    speaks(worker, voice="cdteam", rate=24000)
    assert said == [("Hello", "nu-nhe-nhang", 1.0), ("Hello", "cdteam", 1.5)]
