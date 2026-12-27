"""``Wav2Vec2PhonemeRecogniser`` against a fake ``onnxruntime``: greedy CTC collapse to timed
phonemes, padding, windows, and a language's symbol mask."""

from __future__ import annotations

import json
import math
import sys
import types

import numpy
import pytest

from omnia_infer.engines.stt.backends.wav2vec2_onnx.worker.alignment import (
    CtcAlignment,
    PhonemeTokens,
)
from omnia_infer.engines.stt.backends.wav2vec2_onnx.worker.recogniser import (
    Wav2Vec2PhonemeRecogniser,
)
from omnia_infer.engines.stt.worker.transcription import (
    SAMPLE_RATE,
    RecognitionRequest,
    ScoringRequest,
)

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
    return tmp_path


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


def test_it_hears_phonemes_and_never_a_prompt():
    assert Wav2Vec2PhonemeRecogniser.output == "phonemes"
    assert not Wav2Vec2PhonemeRecogniser.accepts_prompt


def test_ctc_collapses_repeats_and_blanks_into_timed_phonemes(model_dir, monkeypatch):
    frames = _frames(0, 2, 2, 0, 3, 3, 3, 4, 0, 4)
    _FakeOrt(monkeypatch, frames)
    recogniser = Wav2Vec2PhonemeRecogniser(str(model_dir),
                                           tables={"stt.wav2vec2_onnx": {"pad_seconds": 0}})
    recogniser.load()

    recognition = recogniser.recognise(numpy.zeros(SAMPLE_RATE, numpy.float32), _request())

    assert recogniser.frame_samples == 320
    assert [(p.symbol, p.start, p.end) for p in recognition.phonemes] == [
        ("s", 0.02, 0.06), ("ɜː", 0.08, 0.14), ("v", 0.14, 0.16), ("v", 0.18, 0.2)]
    assert recognition.phonemes[0].probability == pytest.approx(1.0, abs=0.01)
    (segment,) = recognition.segments
    assert segment.text == "s ɜː v v" and segment.avg_logprob == pytest.approx(0.0, abs=0.01)


def test_the_take_is_padded_and_times_are_the_take_s_own(model_dir, monkeypatch):
    fake = _FakeOrt(monkeypatch, _frames(0, 0, 0, 0, 2))
    recogniser = Wav2Vec2PhonemeRecogniser(str(model_dir))
    recogniser.load()

    recognition = recogniser.recognise(numpy.zeros(SAMPLE_RATE, numpy.float32), _request())

    assert fake.inputs[-1] == 2 * SAMPLE_RATE  # half a second either side
    assert recognition.phonemes[0].start == 0.0  # 0.08 s into the padding: clamped to 0


def test_a_language_mask_keeps_only_its_symbols(model_dir, monkeypatch):
    frames = _frames(6)
    frames[0, 2] = -0.5  # "s" is second best
    _FakeOrt(monkeypatch, frames)
    table = {"pad_seconds": 0, "masks": {"en": ["s", "ɜː", "v", "f"]}}
    recogniser = Wav2Vec2PhonemeRecogniser(str(model_dir), tables={"stt.wav2vec2_onnx": table})
    recogniser.load()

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
        Wav2Vec2PhonemeRecogniser(str(tmp_path)).load()


def test_its_table_and_inventory(model_dir):
    recogniser = Wav2Vec2PhonemeRecogniser(str(model_dir), tables={"stt.wav2vec2_onnx": {
        "inventory": "gruut-ipa", "g2p_voices": {"en": "en-gb"}, "model_file": "m.onnx"}})
    assert (recogniser.inventory, dict(recogniser.g2p_voices), recogniser.model_file) == (
        "gruut-ipa", {"en": "en-gb"}, "m.onnx")
    assert not recogniser.word_timestamps


def _log_rows(*rows):
    """Per-frame log distributions from probability rows (each normalised)."""
    values = numpy.asarray(rows, dtype=numpy.float64)
    return numpy.log(values / values.sum(axis=1, keepdims=True))


def _brute_force(log_probs, targets, blank=0):
    """The CTC likelihood by enumerating every frame path that collapses to ``targets``."""
    import itertools

    total = 0.0
    frames, vocab = log_probs.shape
    for path in itertools.product(range(vocab), repeat=frames):
        collapsed = [t for i, t in enumerate(path) if t != blank and (i == 0 or t != path[i - 1])]
        if collapsed == list(targets):
            total += math.exp(sum(log_probs[i][t] for i, t in enumerate(path)))
    return math.log(total) if total else -math.inf


class TestCtcAlignment:
    LOG_PROBS = _log_rows([0.5, 0.3, 0.2], [0.2, 0.5, 0.3], [0.3, 0.2, 0.5], [0.6, 0.2, 0.2])

    @pytest.mark.parametrize("targets", [(1,), (2,), (1, 2), (2, 1), (1, 1), (1, 2, 1)])
    def test_it_sums_every_alignment(self, targets):
        assert CtcAlignment(0).log_likelihood(self.LOG_PROBS, targets) == pytest.approx(
            _brute_force(self.LOG_PROBS, targets))

    def test_too_few_frames_is_impossible(self):
        # "a a" needs a blank between them: three frames, and there are two.
        assert CtcAlignment(0).log_likelihood(self.LOG_PROBS[:2], (1, 1)) == -math.inf
        assert CtcAlignment(0).log_likelihood(self.LOG_PROBS, ()) == -math.inf


class TestPhonemeTokens:
    VOCAB = {"<pad>": 0, "p": 1, "aʊ": 2, "a": 3, "n": 4, "s": 5, "d": 6, "z": 7, "|": 8}

    def test_stress_and_ties_are_dropped_and_known_symbols_kept(self):
        tokens = PhonemeTokens(self.VOCAB, ("<pad>", "|"))
        assert tokens.symbols(["p", "ˈaʊ", "n", "s"]) == ("p", "aʊ", "n", "s")
        assert tokens.ids(["p", "aʊ"]) == [1, 2]

    def test_an_unknown_symbol_splits_into_the_longest_known_pieces(self):
        tokens = PhonemeTokens(self.VOCAB, ("<pad>", "|"))
        assert tokens.symbols(["dz", "aʊn", "ʔ", "|"]) == ("d", "z", "aʊ", "n")


def _scoring_frames():
    """Six frames that sound like /s ɜː f/: blank, s, ɜː, ɜː, f, blank (f a near tie with v)."""
    frames = _frames(0, 2, 3, 3, 5, 0, low=-6.0)
    frames[4, 4] = -1.5  # "v" is second best where "f" is
    return frames


class TestScoreSounds:
    def _recogniser(self, model_dir, monkeypatch, frames):
        _FakeOrt(monkeypatch, frames)
        recogniser = Wav2Vec2PhonemeRecogniser(str(model_dir), tables={"stt.wav2vec2_onnx": {
            "pad_seconds": 0}})
        recogniser.load()
        return recogniser

    def test_it_scores(self):
        assert Wav2Vec2PhonemeRecogniser.scores

    def test_the_closer_phonemes_score_higher_per_phoneme_and_it_says_what_it_heard(
            self, model_dir, monkeypatch):
        recogniser = self._recogniser(model_dir, monkeypatch, _scoring_frames())
        request = ScoringRequest(("serf", "serve", "Xyzzy"), "en",
                                 (("s", "ˈɜː", "f"), ("s", "ˈɜː", "v"), ()))

        sounds = recogniser.score_sounds(numpy.zeros(SAMPLE_RATE, numpy.float32), request)

        assert [p.symbol for p in sounds.heard] == ["s", "ɜː", "f"]
        serf, serve, unknown = sounds.scores
        assert (serf.tokens, serf.phonemes) == (3, ("s", "ɜː", "f"))
        assert serve.phonemes == ("s", "ɜː", "v")
        assert serf.logprob > serve.logprob > unknown.logprob
        assert (unknown.tokens, unknown.phonemes) == (0, ())
        log_probs = recogniser._logits(recogniser._session, numpy.zeros(1, numpy.float32))
        assert serf.logprob == pytest.approx(
            CtcAlignment(0).log_likelihood(log_probs, [2, 3, 5]) / 3, abs=1e-4)

    def test_the_whole_clip_is_one_window_with_its_padding(self, model_dir, monkeypatch):
        fake = _FakeOrt(monkeypatch, _scoring_frames())
        recogniser = Wav2Vec2PhonemeRecogniser(str(model_dir))
        recogniser.load()
        recogniser.score_sounds(numpy.zeros(SAMPLE_RATE, numpy.float32),
                                ScoringRequest(("serf",), "en", (("s", "ɜː", "f"),)))
        assert fake.inputs[-1] == 2 * SAMPLE_RATE
