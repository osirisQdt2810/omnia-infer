"""``SileroDetector``: the state and the context each listen carries (over a fake session), and,
where the engine's env and the pinned file are here (CI's voice-activity legs,
``OMNIA_INFER_VAD_MODEL_DIR``), the real model on made sounds."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

numpy = pytest.importorskip("numpy")

from omnia_infer.workers.vad.detectors.silero.backend import (  # noqa: E402
    SileroDetector,
    SileroState,
)

MODEL_DIR = os.environ.get("OMNIA_INFER_VAD_MODEL_DIR", "")


class _Session:
    def __init__(self):
        self.inputs = []

    def run(self, _names, inputs):
        self.inputs.append(inputs)
        return numpy.array([[0.25]], numpy.float32), inputs["state"] + 1


def test_a_listen_carries_its_state_and_the_end_of_the_last_window():
    session = _Session()
    state = SileroState(session)
    first = numpy.arange(512, dtype=numpy.float32)
    assert state.probability(first) == 0.25
    state.probability(numpy.zeros(512, numpy.float32))
    one, two = session.inputs
    assert one["input"].shape == (1, 576) and not one["input"][0, :64].any()
    assert (two["input"][0, :64] == first[-64:]).all()
    assert not one["state"].any() and (two["state"] == 1).all()
    assert int(one["sr"]) == 16000
    SileroState(session).probability(first)
    assert not session.inputs[-1]["state"].any()


@pytest.mark.skipif(not MODEL_DIR, reason="needs the engine's env and the pinned model")
def test_the_real_model_hears_no_speech_in_silence_noise_or_a_tone():
    detector = SileroDetector(Path(MODEL_DIR))
    assert not detector.loaded
    detector.load()
    noise = numpy.random.default_rng(0).normal(0, 0.05, 16000).astype(numpy.float32)
    tone = 0.3 * numpy.sin(2 * numpy.pi * 1000 * numpy.arange(16000) / 16000).astype(numpy.float32)
    for sound in (numpy.zeros(16000, numpy.float32), noise, tone):
        listen = detector.listen()
        heard = [listen.probability(sound[n:n + 512]) for n in range(0, 15872, 512)]
        assert max(heard[4:]) < 0.5, max(heard)
