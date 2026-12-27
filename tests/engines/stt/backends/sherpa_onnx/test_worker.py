"""``SherpaOnnxRecogniser`` against a fake ``sherpa_onnx``: its two families' files, words from
token times, confidence from token log probabilities, and long takes cut into pieces."""

from __future__ import annotations

import argparse
import os
import sys
import types

import numpy
import pytest

from omnia_infer.engines.stt.backends.sherpa_onnx.worker.recogniser import SherpaOnnxRecogniser
from omnia_infer.engines.stt.worker.transcription import SAMPLE_RATE, RecognitionRequest


def _in_w(name: str) -> str:
    """``name`` in the fake model folder ``/w``, with this OS's separator."""
    return os.path.join("/w", name)

REQUEST = RecognitionRequest(language="en", initial_prompt=None, word_timestamps=True,
                             temperature=None, vad=True)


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


def _recogniser(model_type="nemo_transducer", **table):
    return SherpaOnnxRecogniser("/w", cpu_threads=2,
                                tables={"stt.sherpa_onnx": {"model_type": model_type, **table}})


def test_a_transducer_loads_its_four_files_and_warms_up(monkeypatch):
    fake = _FakeSherpa(monkeypatch)
    recogniser = _recogniser()
    recogniser.load()

    kind, kwargs = fake.built[0]
    assert kind == "transducer" and recogniser.loaded
    assert {k: kwargs[k] for k in ("encoder", "decoder", "joiner", "tokens")} == {
        "encoder": _in_w("encoder.int8.onnx"), "decoder": _in_w("decoder.int8.onnx"),
        "joiner": _in_w("joiner.int8.onnx"), "tokens": _in_w("tokens.txt")}
    assert (kwargs["num_threads"], kwargs["model_type"], kwargs["decoding_method"]) == (
        2, "nemo_transducer", "greedy_search")
    assert fake.pieces == [SAMPLE_RATE]
    assert recogniser.word_timestamps
    assert recogniser.describe() == "cpu (nemo_transducer, 2 threads)"


def test_moonshine_loads_its_five_files_and_has_no_word_times(monkeypatch):
    fake = _FakeSherpa(monkeypatch)
    recogniser = _recogniser("moonshine")
    recogniser.load()

    kind, kwargs = fake.built[0]
    assert kind == "moonshine"
    assert kwargs["preprocessor"] == _in_w("preprocess.onnx")
    assert kwargs["cached_decoder"] == _in_w("cached_decode.int8.onnx")
    assert not recogniser.word_timestamps


def test_tokens_become_words_with_times_and_probabilities(monkeypatch):
    result = _Result(" Serve the ball.", [" S", "er", "ve", " the", " ball", "."],
                     [0.0, 0.08, 0.24, 0.4, 0.56, 0.72], [0.08, 0.16, 0.08, 0.16, 0.16, 0.08],
                     [-0.1, -0.1, -0.1, 0.0, -0.2, 0.0])
    fake = _FakeSherpa(monkeypatch, [_Result(), result])
    recogniser = _recogniser()
    recogniser.load()

    recognition = recogniser.recognise(numpy.zeros(SAMPLE_RATE, numpy.float32), REQUEST)

    (segment,) = recognition.segments
    assert segment.text == "Serve the ball."
    assert [(w.word, w.start, round(w.end, 2)) for w in segment.words] == [
        (" Serve", 0.0, 0.32), (" the", 0.4, 0.56), (" ball.", 0.56, 0.8)]
    assert round(segment.words[0].probability, 3) == round(numpy.exp(-0.1), 3)
    assert segment.avg_logprob == pytest.approx(-0.5 / 6)
    assert recognition.info.language == "en" and fake.pieces[-1] == SAMPLE_RATE


def test_no_log_probabilities_means_no_confidence_and_silence_no_segment(monkeypatch):
    _FakeSherpa(monkeypatch, [_Result(), _Result("Surf", [" Sur", "f"]), _Result("")])
    recogniser = _recogniser("moonshine")
    recogniser.load()

    (segment,) = recogniser.recognise(numpy.zeros(8000, numpy.float32), REQUEST).segments
    assert (segment.avg_logprob, segment.words) == (None, ())
    assert recogniser.recognise(numpy.zeros(8000, numpy.float32), REQUEST).segments == ()


def test_a_long_take_is_decoded_in_pieces(monkeypatch):
    fake = _FakeSherpa(monkeypatch)
    recogniser = _recogniser("moonshine", max_segment_seconds=10)
    recogniser.load()

    recogniser.recognise(numpy.ones(SAMPLE_RATE * 25, numpy.float32), REQUEST)

    assert len(fake.pieces) == 1 + 3 and sum(fake.pieces[1:]) == SAMPLE_RATE * 25


def test_an_unknown_family_stops_the_worker():
    with pytest.raises(SystemExit, match="model_type"):
        _recogniser("nemo_canary")


def test_it_is_built_from_the_command_line():
    namespace = argparse.Namespace(model_dir="/w", cpu_threads=3, additional_config="")
    recogniser = SherpaOnnxRecogniser.from_args(namespace)
    assert (recogniser.model_dir, recogniser.cpu_threads, recogniser.model_type) == (
        "/w", 3, "nemo_transducer")
    assert not SherpaOnnxRecogniser.accepts_prompt
