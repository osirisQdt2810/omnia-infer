"""``SherpaOnnxRecogniser`` against a fake ``sherpa_onnx``: its two families' files, and what is
heard in a piece."""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import numpy

from omnia_infer.engines.stt.backends.sherpa_onnx.worker.families import FAMILIES
from omnia_infer.engines.stt.backends.sherpa_onnx.worker.recogniser import SherpaOnnxRecogniser
from omnia_infer.engines.stt.worker.audio import SAMPLE_RATE
from omnia_infer.engines.stt.worker.pieces.base import HeardPiece, HeardToken
from omnia_infer.library.catalog.models import ModelCatalog
from tests.engines.stt.recognisers import made


def _in_w(name: str) -> str:
    """``name`` in the fake model folder ``/w``, with this OS's separator."""
    return str(Path("/w") / name)


class _Result:
    def __init__(self, text="", tokens=(), timestamps=(), durations=(), ys_log_probs=()):
        self.text, self.tokens, self.timestamps = text, list(tokens), list(timestamps)
        self.durations, self.ys_log_probs = list(durations), list(ys_log_probs)


class _FakeSherpa:
    """``sherpa_onnx.OfflineRecognizer`` whose streams answer ``results`` in turn."""

    def __init__(self, monkeypatch, results=()):
        self.built: list[tuple[str, dict]] = []
        self.pieces: list[int] = []
        self.results = list(results)
        fake = self

        class _Stream:
            def accept_waveform(self, rate, samples):
                fake.pieces.append(len(samples))

            @property
            def result(self):
                return fake.results.pop(0) if fake.results else _Result()

        class _Recognizer:
            def create_stream(self):
                return _Stream()

            def decode_stream(self, stream):
                pass

        class OfflineRecognizer:
            @staticmethod
            def from_transducer(**kwargs):
                fake.built.append(("transducer", kwargs))
                return _Recognizer()

            @staticmethod
            def from_moonshine(**kwargs):
                fake.built.append(("moonshine", kwargs))
                return _Recognizer()

        monkeypatch.setitem(sys.modules, "sherpa_onnx",
                            types.SimpleNamespace(OfflineRecognizer=OfflineRecognizer))


def _recogniser(model_type="nemo_transducer"):
    return made(SherpaOnnxRecogniser, cpu_threads=2, model_type=model_type)


def test_a_transducer_loads_its_four_files_and_warms_up(monkeypatch):
    fake = _FakeSherpa(monkeypatch)
    recogniser = _recogniser()
    recogniser.load()

    kind, kwargs = fake.built[0]
    assert kind == "transducer"
    assert {k: kwargs[k] for k in ("encoder", "decoder", "joiner", "tokens")} == {
        "encoder": _in_w("encoder.int8.onnx"), "decoder": _in_w("decoder.int8.onnx"),
        "joiner": _in_w("joiner.int8.onnx"), "tokens": _in_w("tokens.txt")}
    assert (kwargs["num_threads"], kwargs["model_type"], kwargs["decoding_method"]) == (
        2, "nemo_transducer", "greedy_search")
    assert fake.pieces == [SAMPLE_RATE]
    assert recogniser.word_timestamps
    assert recogniser.describe() == "cpu, nemo_transducer, 2 threads"


def test_moonshine_loads_its_five_files_and_has_no_word_times(monkeypatch):
    fake = _FakeSherpa(monkeypatch)
    recogniser = _recogniser("moonshine")
    recogniser.load()

    kind, kwargs = fake.built[0]
    assert kind == "moonshine"
    assert kwargs["preprocessor"] == _in_w("preprocess.onnx")
    assert kwargs["cached_decoder"] == _in_w("cached_decode.int8.onnx")
    assert "model_type" not in kwargs and kwargs["decoding_method"] == "greedy_search"
    assert not recogniser.word_timestamps


def _heard(monkeypatch, result) -> HeardPiece:
    fake = _FakeSherpa(monkeypatch, [_Result(), result])
    recogniser = _recogniser()
    recogniser.load()
    piece = recogniser.hear(numpy.zeros(8000, numpy.float32))
    assert fake.pieces == [SAMPLE_RATE, 8000]
    return piece


def test_a_piece_is_heard_with_the_times_of_its_tokens(monkeypatch):
    assert _heard(monkeypatch, _Result(" Serve", [" S", "erve"], [0.0, 0.08], [0.08, 0.16],
                                       [-0.1, -0.2])) == HeardPiece("Serve", (
        HeardToken(" S", 0.0, 0.08, -0.1), HeardToken("erve", 0.08, 0.24, -0.2)))


def test_what_it_leaves_out_is_not_made_up(monkeypatch):
    """No times, no words; no durations, a token's usual one; no probabilities, no confidence."""
    assert _heard(monkeypatch, _Result("Surf", ["Sur", "f"])) == HeardPiece("Surf")
    assert _heard(monkeypatch, _Result("Surf", ["Surf"], [0.4])) == HeardPiece(
        "Surf", (HeardToken("Surf", 0.4, 0.4 + 0.08),))
    assert _heard(monkeypatch, _Result("")) == HeardPiece("")


def test_every_model_of_the_catalog_is_of_a_family_it_knows():
    said = {variant.additional_config["stt.sherpa_onnx"]["model_type"]
            for spec in ModelCatalog().models() for variant in spec.variants
            if variant.engine == "sherpa_onnx"}
    assert said == set(FAMILIES)


def test_it_takes_short_pieces_no_prompt_and_up_to_four_threads_unless_told():
    assert SherpaOnnxRecogniser.piece_seconds == 25.0 and not SherpaOnnxRecogniser.accepts_prompt
    assert made(SherpaOnnxRecogniser).threads == max(1, min(4, os.cpu_count() or 1))
