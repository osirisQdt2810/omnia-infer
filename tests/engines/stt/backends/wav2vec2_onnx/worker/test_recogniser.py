"""``Wav2Vec2PhonemeRecogniser`` against a fake ``onnxruntime``: greedy CTC collapse to timed
phonemes, padding, windows, a language's symbol mask, and candidates scored by their sounds."""

from __future__ import annotations

import json
import sys
import types

import numpy
import pytest

from omnia_infer.engines.stt.backends.wav2vec2_onnx.worker import recogniser as wav2vec2
from omnia_infer.engines.stt.backends.wav2vec2_onnx.worker.alignment import CtcAlignment
from omnia_infer.engines.stt.backends.wav2vec2_onnx.worker.recogniser import (
    Wav2Vec2PhonemeRecogniser,
)
from omnia_infer.engines.stt.worker.audio import SAMPLE_RATE
from omnia_infer.engines.stt.worker.transcription import (
    RecognitionRequest,
    ReplyRequest,
    ScoringRequest,
)
from tests.engines.stt.recognisers import made

VOCAB = {"<pad>": 0, "<s>": 1, "s": 2, "ɜː": 3, "v": 4, "f": 5, "ʃ": 6}


def _request(language="en"):
    return RecognitionRequest(language=language, initial_prompt=None, word_timestamps=False,
                              temperature=None, vad=False)


def _frames(*ids, low=-9.0):
    """Log-probability-like rows: each frame's ``id`` near certain."""
    rows = numpy.full((len(ids), len(VOCAB)), low, dtype=numpy.float32)
    for row, token in enumerate(ids):
        rows[row, token] = 0.0
    return rows


@pytest.fixture
def model_dir(tmp_path):
    (tmp_path / "vocab.json").write_text(json.dumps(VOCAB), encoding="utf-8")
    (tmp_path / "config.json").write_text(json.dumps({"conv_stride": [5, 2, 2, 2, 2, 2, 2]}))
    (tmp_path / "onnx").mkdir()
    (tmp_path / "onnx" / "model_quantized.onnx").write_bytes(b"onnx")
    (tmp_path / "g2p").mkdir()
    (tmp_path / "g2p" / "cmudict.dict").write_text("serf S ER1 F\nserve S ER1 V\n")
    return tmp_path


def _loaded(model_dir, **told) -> Wav2Vec2PhonemeRecogniser:
    recogniser = made(Wav2Vec2PhonemeRecogniser, model_dir, g2p="cmudict", **told)
    recogniser.load()
    return recogniser


@pytest.fixture
def unpadded(monkeypatch):
    monkeypatch.setattr(wav2vec2, "PAD_SECONDS", 0.0)


class _FakeOrt:
    def __init__(self, monkeypatch, frames):
        self.inputs: list[int] = []
        fake = self

        class _Session:
            def __init__(self, path, options, providers):
                fake.path, fake.providers = path, providers

            def get_inputs(self):
                return [types.SimpleNamespace(name="input_values")]

            def run(self, _outputs, feeds):
                fake.inputs.append(feeds["input_values"].shape[1])
                return [frames[None, :, :]]

        module = types.SimpleNamespace(InferenceSession=_Session,
                                       SessionOptions=lambda: types.SimpleNamespace())
        monkeypatch.setitem(sys.modules, "onnxruntime", module)


def test_it_hears_sounds_and_never_a_prompt():
    assert Wav2Vec2PhonemeRecogniser.hears == "sounds" and Wav2Vec2PhonemeRecogniser.scores
    assert not Wav2Vec2PhonemeRecogniser.accepts_prompt


@pytest.mark.usefixtures("unpadded")
def test_ctc_collapses_repeats_and_blanks_into_timed_phonemes(model_dir, monkeypatch):
    frames = _frames(0, 2, 2, 0, 3, 3, 3, 4, 0, 4)
    _FakeOrt(monkeypatch, frames)
    recogniser = _loaded(model_dir)

    recognition = recogniser.recognise(numpy.zeros(SAMPLE_RATE, numpy.float32), _request())

    assert recogniser.frame_samples == 320 and not recogniser.word_timestamps
    assert [(p.symbol, p.start, p.end) for p in recognition.phonemes] == [
        ("s", 0.02, 0.06), ("ɜː", 0.08, 0.14), ("v", 0.14, 0.16), ("v", 0.18, 0.2)]
    assert recognition.phonemes[0].probability == pytest.approx(1.0, abs=0.01)
    (segment,) = recognition.segments
    assert segment.text == "s ɜː v v" and segment.avg_logprob == pytest.approx(0.0, abs=0.01)


def test_the_take_is_padded_and_times_are_the_take_s_own(model_dir, monkeypatch):
    fake = _FakeOrt(monkeypatch, _frames(0, 0, 0, 0, 2))
    recogniser = _loaded(model_dir)

    recognition = recogniser.recognise(numpy.zeros(SAMPLE_RATE, numpy.float32), _request())

    assert fake.path == str(model_dir / "onnx" / "model_quantized.onnx")
    assert fake.inputs[-1] == 2 * SAMPLE_RATE  # half a second either side
    assert recognition.phonemes[0].start == 0.0  # 0.08 s into the padding: clamped to 0


@pytest.mark.usefixtures("unpadded")
def test_a_language_mask_keeps_only_its_symbols(model_dir, monkeypatch):
    frames = _frames(6)
    frames[0, 2] = -0.5  # "s" is second best
    _FakeOrt(monkeypatch, frames)
    recogniser = _loaded(model_dir, masks={"en": ["s", "ɜː", "v", "f"]})

    english = recogniser.recognise(numpy.zeros(SAMPLE_RATE, numpy.float32), _request("en-US"))
    other = recogniser.recognise(numpy.zeros(SAMPLE_RATE, numpy.float32), _request("de"))

    assert [p.symbol for p in english.phonemes] == ["s"]
    assert [p.symbol for p in other.phonemes] == ["ʃ"]


def test_windows_join_a_short_tail():
    assert Wav2Vec2PhonemeRecogniser.windows(10 * SAMPLE_RATE, 4 * SAMPLE_RATE) == [
        (0, 64000), (64000, 128000), (128000, 160000)]
    assert Wav2Vec2PhonemeRecogniser.windows(8 * SAMPLE_RATE + 100, 4 * SAMPLE_RATE) == [
        (0, 64000), (64000, 128100)]


def test_no_vocabulary_is_a_load_error(tmp_path, monkeypatch):
    _FakeOrt(monkeypatch, _frames(0))
    with pytest.raises(FileNotFoundError, match="vocab.json"):
        _loaded(tmp_path)


@pytest.mark.usefixtures("unpadded")
def test_a_reply_is_the_symbols_heard_and_unless_text_is_wanted_their_alphabet(
        model_dir, monkeypatch):
    _FakeOrt(monkeypatch, _frames(0, 2, 3, 4))
    recogniser = _loaded(model_dir, inventory="gruut-ipa")
    found = recogniser.recognise(numpy.zeros(SAMPLE_RATE, numpy.float32), _request())

    assert recogniser.reply(found, ReplyRequest("text")) == "s ɜː v"
    reply = recogniser.reply(found, ReplyRequest("json", reference_text="serve"))
    assert (reply["text"], reply["phoneme_inventory"]) == ("s ɜː v", "gruut-ipa")
    assert reply["reference_phonemes"] == [{"word": "serve", "phonemes": ["s", "ˈɜː", "v"]}]


def _scoring_frames():
    """Six frames that sound like /s ɜː f/: blank, s, ɜː, ɜː, f, blank (f a near tie with v)."""
    frames = _frames(0, 2, 3, 3, 5, 0, low=-6.0)
    frames[4, 4] = -1.5  # "v" is second best where "f" is
    return frames


class TestScore:
    @pytest.mark.usefixtures("unpadded")
    @pytest.mark.parametrize("language", ["en", None])  # its G2P reads English by default
    def test_the_closer_phonemes_score_higher_per_phoneme_and_it_says_what_it_heard(
            self, model_dir, monkeypatch, language):
        _FakeOrt(monkeypatch, _scoring_frames())
        recogniser = _loaded(model_dir)

        scores = recogniser.score(numpy.zeros(SAMPLE_RATE, numpy.float32),
                                  ScoringRequest(("serf", "serve", "Xyzzy"), language))

        assert scores.language == "en"
        assert scores.more == {"phoneme_inventory": "espeak-ipa", "heard": "s ɜː f"}
        serf, serve, unknown = scores.rows
        assert (serf.tokens, serf.phonemes) == (3, ("s", "ɜː", "f"))
        assert serve.phonemes == ("s", "ɜː", "v")
        assert serf.logprob > serve.logprob > unknown.logprob
        assert (unknown.tokens, unknown.phonemes) == (0, ())
        log_probs = recogniser._logits(recogniser._session, numpy.zeros(1, numpy.float32))
        assert serf.logprob == pytest.approx(
            CtcAlignment(0).log_likelihood(log_probs, [2, 3, 5]) / 3, abs=1e-4)

    def test_the_whole_clip_is_one_window_with_its_padding(self, model_dir, monkeypatch):
        fake = _FakeOrt(monkeypatch, _scoring_frames())
        _loaded(model_dir).score(numpy.zeros(SAMPLE_RATE, numpy.float32),
                                 ScoringRequest(("serf",), "en"))
        assert fake.inputs[-1] == 2 * SAMPLE_RATE
