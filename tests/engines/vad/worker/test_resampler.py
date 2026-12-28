"""``Resampler``: a recording at the model's rate, the same whatever the chunks, what the model
cannot hear left out, and every window still at its own time."""

from __future__ import annotations

import pytest

numpy = pytest.importorskip("numpy")

from omnia_infer.engines.vad.worker.resampler import Resampler  # noqa: E402


def _tone(hertz, rate, seconds=1.0):
    return numpy.sin(2 * numpy.pi * hertz * numpy.arange(int(rate * seconds)) / rate).astype(
        numpy.float32)


def _through(resampler, samples, chunk):
    return numpy.concatenate([resampler.feed(samples[n:n + chunk])
                              for n in range(0, len(samples), chunk)])


@pytest.mark.parametrize("rate", [8000, 22050, 44100, 48000, 96000])
def test_a_voice_s_tone_comes_out_the_same_tone_at_the_same_time(rate):
    heard = _through(Resampler(rate, 16000), _tone(440, rate), 960)
    expected = _tone(440, 16000)[: len(heard)]
    assert abs(len(heard) - 16000) < 40
    assert numpy.abs(heard[200:-200] - expected[200:-200]).max() < 0.02


def test_the_chunks_do_not_change_the_audio():
    samples = _tone(300, 48000)
    whole = _through(Resampler(48000, 16000), samples, len(samples))
    for chunk in (1, 37, 960, 4096):
        small = _through(Resampler(48000, 16000), samples[:9600], chunk)
        assert numpy.allclose(small, whole[: len(small)], atol=1e-5)


def test_hiss_the_model_cannot_hear_does_not_fold_onto_the_voice():
    heard = _through(Resampler(48000, 16000), _tone(11000, 48000), 960)
    assert numpy.abs(heard[200:-200]).max() < 0.02


def test_the_model_s_own_rate_passes_untouched():
    resampler, samples = Resampler(16000, 16000), _tone(440, 16000)
    assert resampler.feed(samples) is samples and resampler.delay_ms == 0.0


@pytest.mark.parametrize("rate", [44100, 48000])
def test_a_window_is_whole_once_its_audio_and_the_delay_have_arrived(rate):
    resampler = Resampler(rate, 16000)
    needed = int(rate * (0.032 + resampler.delay_ms / 1000)) + 1
    assert len(resampler.feed(numpy.zeros(needed, numpy.float32))) >= 512
    assert resampler.delay_ms < 1.0
