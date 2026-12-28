"""``VieneuSynthesizer`` for real, on this machine's processor: VieNeu-TTS in this engine's own
environment (CI's ``Vietnamese speech`` legs install its lock).

Runs where the hidden, test-only ``OMNIA_INFER_TTS_MODEL_DIR`` names a folder holding the model's
pinned files (``omnia-infer models fetch vieneu-tts-v3-turbo`` writes them under
``<models>/tts/vieneu-tts-v3-turbo``). Skipped everywhere else."""

from __future__ import annotations

import io
import os
import sys
import time
from pathlib import Path

import pytest

from omnia_infer.engines.tts.backends.vieneu.worker.pace import Pace
from omnia_infer.engines.tts.backends.vieneu.worker.synthesizer import VieneuSynthesizer
from omnia_infer.library.catalog import ModelCatalog
from tests.engines.tts.speaking import ask

#: Two bytes a sample, 48,000 samples a second.
SECOND = 2 * 48000


@pytest.fixture(scope="module")
def worker():
    pytest.importorskip("vieneu")
    named = os.environ.get("OMNIA_INFER_TTS_MODEL_DIR", "")
    if not named:
        pytest.skip("OMNIA_INFER_TTS_MODEL_DIR names no model folder")
    loaded = VieneuSynthesizer("vieneu-tts-v3-turbo", Path(named))
    began = time.monotonic()
    loaded.load()
    print(f"\nloaded in {time.monotonic() - began:.1f} s")
    return loaded


def test_its_voices_are_the_catalog_s_and_no_package_it_can_do_without_is_loaded(worker):
    listed = ModelCatalog().get("vieneu-tts-v3-turbo").voices
    assert {voice.id for voice in listed} == {worker.plain(name) for name in worker.voices}
    assert not {"torch", "gradio", "librosa", "huggingface_hub", "perth"} & set(sys.modules)


@pytest.mark.parametrize("text, least, most", [
    ("mèo", 0.3, 1.5), ("xin chào các bạn", 0.8, 3), ("3/4 của 25% là bao nhiêu?", 1.5, 7),
    ("Một quả táo màu đỏ nằm trên bàn. " * 6, 9, 30)])
def test_a_text_takes_as_long_as_it_takes_to_say(worker, text, least, most):
    began = time.monotonic()
    seconds = len(worker.speak(text, "Quỳnh Anh", speed=1.0)) / SECOND
    print(f"\n{seconds:.2f} s of sound in {time.monotonic() - began:.2f} s")
    assert least < seconds < most


def test_every_voice_speaks(worker):
    for name in worker.voices:
        assert len(worker.speak("cảm ơn", name, speed=1.0)) > 0.3 * SECOND, name


def test_the_formats_people_ask_for(worker):
    import av

    for form in ("mp3", "opus", "flac", "wav"):
        status, sound, _ = ask(worker, input="xin chào", voice="mai-anh", response_format=form)
        with av.open(io.BytesIO(sound)) as clip:
            assert status == 200 and clip.streams.audio[0].rate == 48000, form


@pytest.mark.parametrize("speed", [0.5, 0.9, 1, 1.25, 2])
def test_another_pace_changes_the_length_and_not_the_pitch(speed):
    pytest.importorskip("av")
    import numpy as np

    tone = np.sin(2 * np.pi * 220 * np.arange(2 * 48000) / 48000).astype("float32")
    paced = Pace.of(tone, 48000, speed)
    assert len(paced) / 48000 == pytest.approx(2 / speed, abs=0.2)
    pitch = np.argmax(np.abs(np.fft.rfft(paced))) * 48000 / len(paced)
    assert pitch == pytest.approx(220, abs=3)
