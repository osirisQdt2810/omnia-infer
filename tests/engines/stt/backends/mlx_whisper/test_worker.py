"""``MlxRecogniser`` against a fake ``mlx_whisper``/``mlx.core``/``numpy`` (no MLX on CI)."""

from __future__ import annotations

import math
import sys
import types

import pytest

from omnia_infer.engines.stt.backends.mlx_whisper.worker.recogniser import MlxRecogniser
from omnia_infer.engines.stt.worker.audio import SAMPLE_RATE
from omnia_infer.engines.stt.worker.transcript_rows import RecognisedSegment
from omnia_infer.engines.stt.worker.transcription import RecognitionRequest, ScoringRequest
from tests.engines.stt.recognisers import made

MIB = 1024 * 1024


def _request(**overrides) -> RecognitionRequest:
    fields = {"language": None, "initial_prompt": None, "word_timestamps": False,
              "temperature": None, "vad": True}
    return RecognitionRequest(**{**fields, **overrides})


class _FakeMlx:
    """The fake ``mlx.core``, ``mlx_whisper`` (with ``timing``) and ``numpy`` in ``sys.modules``."""

    def __init__(self, monkeypatch, result: dict) -> None:
        self.calls: list[tuple[str, object]] = []
        core = types.ModuleType("mlx.core")
        core.set_cache_limit = lambda limit: self.calls.append(("cache_limit", limit))
        core.get_peak_memory = lambda: 1234 * MIB
        mlx = types.ModuleType("mlx")
        mlx.core = core
        timing = types.ModuleType("mlx_whisper.timing")
        timing.dtw = lambda matrix: self.calls.append(("dtw", matrix))
        whisper = types.ModuleType("mlx_whisper")
        whisper.timing = timing

        def transcribe(audio, **kwargs):
            self.calls.append(("transcribe", (len(audio), kwargs)))
            return result

        whisper.transcribe = transcribe
        numpy = types.ModuleType("numpy")
        numpy.float32 = "float32"
        numpy.zeros = lambda shape, dtype=None: (
            [0.0] * shape if isinstance(shape, int) else ("zeros", shape, dtype))
        for name, module in (("mlx", mlx), ("mlx.core", core), ("mlx_whisper", whisper),
                             ("mlx_whisper.timing", timing), ("numpy", numpy)):
            monkeypatch.setitem(sys.modules, name, module)


class TestKwargs:
    def test_no_beam_size_and_no_vad_and_no_conditioning(self):
        recogniser = made(MlxRecogniser)
        options = recogniser.kwargs(_request(language="en", initial_prompt="Anki"))

        assert options == {"path_or_hf_repo": str(recogniser.model_dir), "verbose": None,
                           "language": "en", "initial_prompt": "Anki",
                           "word_timestamps": False, "condition_on_previous_text": False}

    def test_words_skip_hallucinated_silence_and_a_temperature_is_passed_on(self):
        options = made(MlxRecogniser).kwargs(_request(word_timestamps=True, temperature=0.2))

        assert options["hallucination_silence_threshold"] == 2.0
        assert options["temperature"] == 0.2
        assert "beam_size" not in options and "vad_filter" not in options


class TestRecognise:
    def test_openai_whisper_s_dicts_become_segments_and_the_duration_is_the_samples(
            self, monkeypatch):
        rows = [{"id": 0, "seek": 0, "start": 0.0, "end": 1.2, "text": " Paris.",
                 "tokens": [1, 2], "temperature": 0.0, "avg_logprob": -0.2,
                 "compression_ratio": 0.8, "no_speech_prob": 0.01}]
        fake = _FakeMlx(monkeypatch, {"text": " Paris.", "segments": rows, "language": "fr"})

        recognition = made(MlxRecogniser).recognise([0.0] * (SAMPLE_RATE * 2), _request())
        segments, info = recognition.segments, recognition.info

        assert segments == (RecognisedSegment.from_dict(rows[0]),)
        assert (info.language, info.duration) == ("fr", 2.0)
        assert fake.calls[0][1][0] == SAMPLE_RATE * 2

    def test_no_segments_is_an_empty_transcript(self, monkeypatch):
        _FakeMlx(monkeypatch, {"text": "", "segments": [], "language": "en"})

        recognition = made(MlxRecogniser).recognise([0.0], _request())

        assert (recognition.segments, recognition.info.language) == ((), "en")


class TestLoad:
    def test_the_cache_is_capped_then_it_warms_up_on_silence_with_words(self, monkeypatch):
        fake = _FakeMlx(monkeypatch, {"text": "", "segments": [], "language": "en"})
        recogniser = made(MlxRecogniser, cache_limit_mib=128)
        assert not recogniser.loaded

        recogniser.load()

        assert recogniser.loaded
        assert fake.calls[0] == ("cache_limit", 128 * MIB)
        name, (samples, kwargs) = fake.calls[1]
        assert (name, samples, kwargs["word_timestamps"], kwargs["path_or_hf_repo"]) == (
            "transcribe", SAMPLE_RATE, True, str(recogniser.model_dir))
        assert fake.calls[2] == ("dtw", ("zeros", (2, 2), "float32"))
        assert recogniser.describe() == "metal, peak 1234 MiB, greedy decoding"


class TestScore:
    """Teacher-forced scoring against fake MLX modules backed by numpy: a model whose logits
    give the token at each position a fixed share."""

    VOCAB = 8
    EOT = 6

    def _install(self, monkeypatch, *, multilingual: bool = True):
        numpy = pytest.importorskip("numpy")
        calls: dict = {"tokenizer": [], "logits": []}
        test = self

        core = types.ModuleType("mlx.core")
        core.float16, core.float32 = numpy.float16, numpy.float32
        core.array, core.arange = numpy.array, numpy.arange

        def logsumexp(a, axis, keepdims):
            peak = a.max(axis=axis, keepdims=True)
            return peak + numpy.log(numpy.exp(a - peak).sum(axis=axis, keepdims=keepdims))

        core.logsumexp = logsumexp
        mlx = types.ModuleType("mlx")
        mlx.core = core

        class _Model:
            is_multilingual = multilingual
            num_languages = 99
            dims = types.SimpleNamespace(n_mels=80)

            def embed_audio(self, segment):
                calls["embedded"] = segment.shape
                return "encoded"

            def logits(self, tokens, encoded):
                calls["logits"].append(tokens[0].tolist())
                # Every position: token 1 at logit 1, the rest at 0.
                rows = numpy.zeros((1, tokens.shape[1], test.VOCAB))
                rows[..., 1] = 1.0
                return rows

        class _Holder:
            @staticmethod
            def get_model(path, dtype):
                calls["model"] = (path, dtype)
                return _Model()

        class _Tokenizer:
            sot_sequence = (50, 51)
            no_timestamps = 7
            eot = test.EOT

            def encode(self, text):
                return [1] * len(text.strip()) if text.startswith(" ") else []

        def get_tokenizer(multilingual, *, num_languages=99, language=None, task=None):
            calls["tokenizer"].append((multilingual, language, task))
            return _Tokenizer()

        audio = types.ModuleType("mlx_whisper.audio")
        audio.N_FRAMES, audio.N_SAMPLES = 3000, 480000
        audio.log_mel_spectrogram = lambda samples, n_mels, padding: numpy.zeros((100, n_mels))
        audio.pad_or_trim = lambda mel, length, axis: numpy.zeros((length, mel.shape[1]))
        decoding = types.ModuleType("mlx_whisper.decoding")
        decoding.detect_language = lambda model, mel, tokenizer: (None, [{"vi": 0.8, "en": 0.2}])
        tokenizer = types.ModuleType("mlx_whisper.tokenizer")
        tokenizer.get_tokenizer = get_tokenizer
        transcribe = types.ModuleType("mlx_whisper.transcribe")
        transcribe.ModelHolder = _Holder
        whisper = types.ModuleType("mlx_whisper")
        for name, module in (("mlx", mlx), ("mlx.core", core), ("mlx_whisper", whisper),
                             ("mlx_whisper.audio", audio), ("mlx_whisper.decoding", decoding),
                             ("mlx_whisper.tokenizer", tokenizer),
                             ("mlx_whisper.transcribe", transcribe)):
            monkeypatch.setitem(sys.modules, name, module)
        return calls

    def test_each_candidate_is_forced_after_the_start_sequence_over_the_text_tokens(
            self, monkeypatch):
        calls = self._install(monkeypatch)

        recogniser = made(MlxRecogniser)
        scores = recogniser.score([0.0], ScoringRequest(("ab",), "en"))

        assert scores.language == "en" and calls["embedded"] == (1, 3000, 80)
        assert calls["model"][0] == str(recogniser.model_dir)  # the one transcribe() holds
        assert calls["logits"] == [[50, 51, 7, 1, 1]]
        # Over the 6 text tokens (below end-of-text), token 1 has e / (e + 5).
        expected = round(math.log(math.e / (math.e + self.EOT - 1)), 4)
        assert [(s.text, s.logprob, s.tokens) for s in scores.rows] == [("ab", expected, 2)]

    def test_without_a_language_a_multilingual_model_detects_it(self, monkeypatch):
        calls = self._install(monkeypatch)
        scores = made(MlxRecogniser).score([0.0], ScoringRequest(("a",), None))
        assert scores.language == "vi" and calls["tokenizer"][-1] == (True, "vi", "transcribe")

    def test_an_english_only_model_needs_no_detection(self, monkeypatch):
        self._install(monkeypatch, multilingual=False)
        assert made(MlxRecogniser).score([0.0], ScoringRequest(("a",), None)).language == "en"
