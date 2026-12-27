"""``FasterWhisperRecogniser``: the request as faster-whisper's keywords, against a fake model."""

from __future__ import annotations

import math
import sys
import types

import pytest

from omnia_infer.engines.stt.backends.faster_whisper.worker.recogniser import (
    SPEECH_THRESHOLD,
    FasterWhisperRecogniser,
)
from omnia_infer.engines.stt.worker.transcription import RecognitionRequest, ScoringRequest
from omnia_infer.engines.worker.server import RequestError
from tests.engines.stt.recognisers import made


class TestFasterWhisperRecogniser:
    def test_the_request_maps_onto_faster_whisper_s_keywords(self):
        calls = []

        class _Model:
            def transcribe(self, samples, **options):
                calls.append(options)
                return iter(()), types.SimpleNamespace(language="en")

        recogniser = made(FasterWhisperRecogniser, beam_size=3)
        recogniser._model = _Model()
        recognition = recogniser.recognise([0.0], RecognitionRequest(
            language="en", word_timestamps=True, vad=True))

        assert (recognition.segments, recognition.language) == ((), "en")
        assert calls == [{"beam_size": 3, "word_timestamps": True, "language": "en",
                          "initial_prompt": None, "vad_filter": True,
                          "vad_parameters": {"threshold": SPEECH_THRESHOLD}}]

    def test_a_short_clip_is_heard_whole(self):
        calls = []

        class _Model:
            def transcribe(self, samples, **options):
                calls.append(options)
                return iter(()), types.SimpleNamespace(language="en")

        recogniser = made(FasterWhisperRecogniser)
        recogniser._model = _Model()
        recogniser.recognise([0.0], RecognitionRequest(language="en", temperature=0.0))

        assert calls[0]["vad_filter"] is False and "vad_parameters" not in calls[0]

    def test_soft_speech_is_kept(self):
        """Below faster-whisper's own 0.5, above what a quiet room reaches."""
        assert 0.1 <= SPEECH_THRESHOLD <= 0.25

    def test_it_loads_the_model_as_it_was_told_and_mends_pyav_first(self, monkeypatch):
        loaded = []

        def whisper(path, **told):
            assert av.open is not opened
            loaded.append((path, told))
            return "model"

        opened = object()
        av = types.SimpleNamespace(open=opened)
        monkeypatch.setitem(sys.modules, "av", av)
        monkeypatch.setitem(sys.modules, "faster_whisper",
                            types.SimpleNamespace(WhisperModel=whisper))
        recogniser = made(FasterWhisperRecogniser, "/w", device="cuda", compute_type="float16",
                          cpu_threads=4)

        recogniser.load()

        assert recogniser.describe() == "cuda, float16"
        assert loaded == [(str(recogniser.model_dir), {
            "device": "cuda", "compute_type": "float16", "cpu_threads": 4})]


    def test_its_library_decodes_the_audio_and_what_it_cannot_is_refused(self, monkeypatch):
        def decode_audio(file, sampling_rate):
            if file.read() == b"junk":
                raise ValueError("Invalid data")
            return ("samples", sampling_rate)

        monkeypatch.setitem(sys.modules, "faster_whisper",
                            types.SimpleNamespace(decode_audio=decode_audio))
        recogniser = made(FasterWhisperRecogniser)
        assert recogniser.decode(b"wav") == ("samples", 16000)
        with pytest.raises(RequestError, match="can decode: Invalid data"):
            recogniser.decode(b"junk")


class TestScore:
    """Scoring through CTranslate2's ``align`` against a fake model and tokenizer."""

    def _recogniser(self, monkeypatch, *, multilingual: bool = True):
        numpy = pytest.importorskip("numpy")
        calls: dict = {"align": [], "encode": []}

        class _Features:
            nb_max_frames = 3000

            def __call__(self, samples):
                return numpy.zeros((80, 70))

        class _Result:
            def __init__(self, probabilities):
                self.text_token_probs = probabilities

        class _Ct2:
            is_multilingual = multilingual

            def detect_language(self, encoded):
                return [[("<|fr|>", 0.9), ("<|en|>", 0.1)]]

            def align(self, encoded, start, text_tokens, frames):
                calls["align"].append((start, text_tokens, frames))
                return [_Result([0.5] * len(text_tokens[0]))]

        class _Model:
            feature_extractor = _Features()
            hf_tokenizer = "hf"
            model = _Ct2()

            def encode(self, segment):
                calls["encode"].append(segment.shape)
                return "encoded"

        class _Tokenizer:
            def __init__(self, hf, multilingual, task, language):
                calls["tokenizer"] = (multilingual, task, language)
                self.sot_sequence = (1, 2, 3)

            def encode(self, text):
                return [ord(c) for c in text]

        tokenizer = types.ModuleType("faster_whisper.tokenizer")
        tokenizer.Tokenizer = _Tokenizer
        monkeypatch.setitem(sys.modules, "faster_whisper.tokenizer", tokenizer)
        recogniser = made(FasterWhisperRecogniser)
        recogniser._model = _Model()
        return recogniser, calls

    def test_the_clip_is_encoded_once_and_each_candidate_aligned_after_a_space(
            self, monkeypatch):
        recogniser, calls = self._recogniser(monkeypatch)

        scores = recogniser.score([0.0], ScoringRequest(("ab", "abc"), "en"))

        assert scores.language == "en" and not scores.more
        assert calls["encode"] == [(80, 3000)]
        assert calls["tokenizer"] == (True, "transcribe", "en")
        assert calls["align"] == [((1, 2, 3), [[32, 97, 98]], 70),
                                  ((1, 2, 3), [[32, 97, 98, 99]], 70)]
        assert [(s.text, s.logprob, s.tokens) for s in scores.rows] == [
            ("ab", round(math.log(0.5), 4), 3), ("abc", round(math.log(0.5), 4), 4)]

    def test_a_multilingual_model_detects_the_language_without_one(self, monkeypatch):
        recogniser, calls = self._recogniser(monkeypatch)
        scores = recogniser.score([0.0], ScoringRequest(("a",), None))
        assert scores.language == "fr" and calls["tokenizer"][2] == "fr"

    def test_an_english_only_model_scores_in_english(self, monkeypatch):
        recogniser, calls = self._recogniser(monkeypatch, multilingual=False)
        assert recogniser.score([0.0], ScoringRequest(("a",), None)).language == "en"
