"""VieNeu-TTS speaks with its package's preset voices, from the model's pinned folder and nowhere
else."""

from __future__ import annotations

import json
import unicodedata

import numpy
import pytest

from omnia_infer.engines.tts.backends.vieneu.worker.pace import Pace
from omnia_infer.engines.tts.backends.vieneu.worker.synthesizer import VieneuSynthesizer
from omnia_infer.engines.worker.server import RequestError
from omnia_infer.library.catalog import ModelCatalog
from tests.engines.tts.speaking import SAMPLES, ask, install, speaks

PRESETS = {"Phạm Tuyên": {"speaker_emb": [0.5, 1.5], "codes": [[1, 2], [3, 4]]},
           "Đức Trí": {"speaker_emb": [2.5, 3.5], "codes": [[5, 6]]}}


@pytest.fixture
def worker(tmp_path, monkeypatch):
    """The engine over a stand-in for its package; ``worker.said``: what that was asked to say."""
    said, drawn = [], []

    class OnnxV3LiteEngine:
        def __init__(self, **folders):
            assert folders == {"checkpoint_path": str(model), "codec_dir": str(model / "codec"),
                               "onnx_dir": str(model / "onnx_update")}

        def infer(self, phonemes, *, speaker_emb, ref_codes, temperature):
            said.append((phonemes, speaker_emb.tolist(), ref_codes.tolist()))
            drawn.append(temperature)
            return SAMPLES if phonemes != "/nothing/" else SAMPLES[:0]

    model = tmp_path / "model"
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "voices_v3_turbo.json").write_text(json.dumps({"presets": PRESETS}),
                                                              encoding="utf-8")
    install(monkeypatch, "vieneu", __file__=str(tmp_path / "__init__.py"))
    install(monkeypatch, "vieneu._v3_turbo_engine")
    install(monkeypatch, "vieneu._v3_turbo_engine.onnx_runtime_lite",
            OnnxV3LiteEngine=OnnxV3LiteEngine)
    install(monkeypatch, "vieneu_utils")
    install(monkeypatch, "vieneu_utils.core_utils", strip_encoder_pad_frame=lambda codes: codes,
            syllable_count=lambda phonemes: len(phonemes.split()),
            gaps_to_silence=lambda gaps: [len(gap) for gap in gaps],
            join_audio_chunks=lambda sounds, rate, silence_ps: numpy.concatenate([
                sounds[0], *(numpy.concatenate([numpy.zeros(pause, "float32"), sound])
                             for pause, sound in zip(silence_ps, sounds[1:], strict=True))])
            if sounds else numpy.zeros(0, "float32"))
    install(monkeypatch, "vieneu_utils.phonemize_text",
            normalize_to_chunks_v3_with_gaps=lambda text: (
                [piece for piece in text.split("|") if piece], ["."] * text.count("|")),
            phonemize_text_with_emotions=lambda text: f"/{text}/")
    monkeypatch.setattr(Pace, "of", staticmethod(
        lambda sound, rate, speed: said.append(speed) or sound))
    for name in ("onnx_update/config.json", "codec/codec_browser_onnx_meta.json"):
        (model / name).parent.mkdir(parents=True)
        (model / name).write_text("{}")
    loaded = VieneuSynthesizer("vieneu-tts-v3-turbo", model)
    loaded.load()
    assert said.pop(0)[0] == "/xin chào/"  # warmed up
    said.clear()
    drawn.clear()
    loaded.said, loaded.drawn = said, drawn
    return loaded


def test_it_speaks_with_the_voice_named_at_the_pace_asked(worker):
    speaks(worker, voice="Đức Trí", rate=48000)
    assert worker.said == [("/Hello/", [0.5, 1.5], [[1, 2], [3, 4]]), 1.0,
                           ("/Hello/", [2.5, 3.5], [[5, 6]]), 1.5]


@pytest.mark.parametrize("asked", ["Đức Trí", unicodedata.normalize("NFD", "Đức Trí"), "duc-tri",
                                   "Duc Tri", "đức trí"])
def test_a_voice_is_known_by_its_name_and_by_that_name_in_ascii(worker, asked):
    assert worker.voice_for(asked) == "Đức Trí"
    assert worker.voice_for("") == "Phạm Tuyên"


@pytest.mark.parametrize("asked", ["nobody", "Đức", "/home/learner/me.wav", 3])
def test_nothing_but_a_preset_is_a_voice(worker, asked):
    with pytest.raises(RequestError, match="unknown voice"):
        worker.voice_for(asked)


def test_a_long_text_is_said_in_pieces_with_a_pause_between(worker):
    pcm = worker.speak("one|two", "Phạm Tuyên", speed=1.0)
    assert [piece for piece, *_ in worker.said[:2]] == ["/one/", "/two/"]
    assert len(pcm) == 2 * (2 * len(SAMPLES) + 1)


def test_a_word_or_two_is_drawn_more_carefully_than_a_sentence(worker):
    worker.speak("con mèo|con mèo đang ngủ", "Phạm Tuyên", speed=1.0)
    assert worker.drawn == [0.3, 0.8]


@pytest.mark.parametrize("text", ["|", "nothing"])
def test_a_text_with_nothing_to_say_is_refused(worker, text):
    with pytest.raises(RequestError, match="nothing to speak in this text"):
        ask(worker, input=text, response_format="pcm")


def test_the_catalog_s_ids_are_the_names_in_ascii():
    voices = ModelCatalog().get("vieneu-tts-v3-turbo").voices
    assert len({voice.id for voice in voices}) == len(voices)
    for voice in voices:
        assert VieneuSynthesizer.plain(voice.name.rpartition(" (")[0]) == voice.id
