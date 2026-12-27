"""``ParakeetMlxRecogniser`` against a fake ``mlx``/``parakeet_mlx``: bfloat16 weights, a warm-up,
tokens joined into words, and long takes in pieces."""

from __future__ import annotations

import argparse
import math
import sys
import types

import numpy

from omnia_infer.engines.stt.backends.parakeet_mlx.worker.recogniser import ParakeetMlxRecogniser
from omnia_infer.engines.stt.worker.transcription import SAMPLE_RATE, RecognitionRequest

MIB = 1024 * 1024
REQUEST = RecognitionRequest(language=None, initial_prompt="ignored", word_timestamps=True,
                             temperature=None, vad=True)


def _token(text, start, duration, confidence):
    return types.SimpleNamespace(text=text, start=start, duration=duration,
                                 confidence=confidence)


class _FakeParakeet:
    def __init__(self, monkeypatch, results=()):
        self.calls: list = []
        self.results = list(results)
        fake = self

        class _Model:
            preprocessor_config = "cfg"

            def generate(self, mel):
                fake.calls.append(("generate", mel))
                return [fake.results.pop(0) if fake.results
                        else types.SimpleNamespace(text="", tokens=[])]

        core = types.ModuleType("mlx.core")
        core.bfloat16 = "bf16"
        core.set_cache_limit = lambda limit: fake.calls.append(("cache", limit))
        core.get_peak_memory = lambda: 900 * MIB
        core.array = lambda samples: ("array", len(samples))
        mlx = types.ModuleType("mlx")
        mlx.core = core
        audio = types.ModuleType("parakeet_mlx.audio")
        audio.get_logmel = lambda array, config: ("mel", array[1], config)
        package = types.ModuleType("parakeet_mlx")
        package.audio = audio
        package.from_pretrained = lambda path, dtype: fake.calls.append(
            ("load", path, dtype)) or _Model()
        for name, module in (("mlx", mlx), ("mlx.core", core), ("parakeet_mlx", package),
                             ("parakeet_mlx.audio", audio)):
            monkeypatch.setitem(sys.modules, name, module)


def test_it_loads_bfloat16_caps_the_cache_and_warms_up(monkeypatch):
    fake = _FakeParakeet(monkeypatch)
    recogniser = ParakeetMlxRecogniser("/w/mlx", cache_limit_mib=64)
    recogniser.load()

    assert fake.calls[:3] == [("cache", 64 * MIB), ("load", "/w/mlx", "bf16"),
                              ("generate", ("mel", SAMPLE_RATE, "cfg"))]
    assert recogniser.loaded and recogniser.describe() == "metal, peak 900 MiB, bfloat16"


def test_tokens_join_into_words_and_the_offset_is_added(monkeypatch):
    result = types.SimpleNamespace(text=" Serve it.", tokens=[
        _token(" S", 0.0, 0.08, 0.9), _token("erve", 0.08, 0.16, 0.8),
        _token(" it", 0.32, 0.08, 1.0), _token(".", 0.4, 0.08, 1.0)])
    _FakeParakeet(monkeypatch, [types.SimpleNamespace(text="", tokens=[]), result])
    recogniser = ParakeetMlxRecogniser("/w")
    recogniser.load()

    recognition = recogniser.recognise(numpy.zeros(SAMPLE_RATE, numpy.float32), REQUEST)

    (segment,) = recognition.segments
    assert segment.text == "Serve it."
    assert [(w.word, w.start, round(w.end, 2)) for w in segment.words] == [
        (" Serve", 0.0, 0.24), (" it.", 0.32, 0.48)]
    assert round(segment.words[0].probability, 4) == round(math.sqrt(0.72), 4)
    assert recognition.info.language == ""


def test_a_long_take_is_decoded_in_pieces(monkeypatch):
    fake = _FakeParakeet(monkeypatch)
    recogniser = ParakeetMlxRecogniser("/w", tables={"stt.parakeet_mlx": {"chunk_seconds": 10}})
    recogniser.load()

    recogniser.recognise(numpy.ones(SAMPLE_RATE * 25, numpy.float32), REQUEST)

    pieces = [call[1][1] for call in fake.calls if call[0] == "generate"][1:]
    assert len(pieces) == 3 and sum(pieces) == SAMPLE_RATE * 25


def test_it_takes_no_prompt_and_is_built_from_the_command_line():
    namespace = argparse.Namespace(model_dir="/w", cache_limit_mib=128, additional_config="")
    recogniser = ParakeetMlxRecogniser.from_args(namespace)
    assert (recogniser.cache_limit_mib, recogniser.chunk_seconds) == (128, 30.0)
    assert not ParakeetMlxRecogniser.accepts_prompt
