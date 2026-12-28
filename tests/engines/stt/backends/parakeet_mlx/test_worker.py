"""``ParakeetMlxRecogniser`` against a fake ``mlx``/``parakeet_mlx``: bfloat16 weights, a warm-up,
and what is heard in a piece."""

from __future__ import annotations

import math
import sys
import types

import numpy

from omnia_infer.engines.stt.backends.parakeet_mlx.worker.recogniser import ParakeetMlxRecogniser
from omnia_infer.engines.stt.worker.audio import SAMPLE_RATE
from omnia_infer.engines.stt.worker.pieces.base import HeardPiece, HeardToken
from tests.engines.stt.recognisers import made

MIB = 1024 * 1024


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
    recogniser = made(ParakeetMlxRecogniser, cache_limit_mib=64)
    recogniser.load()

    assert fake.calls[:3] == [("cache", 64 * MIB), ("load", str(recogniser.model_dir), "bf16"),
                              ("generate", ("mel", SAMPLE_RATE, "cfg"))]
    assert recogniser.describe() == "metal, peak 900 MiB, bfloat16"


def test_a_piece_is_heard_with_the_times_of_its_tokens(monkeypatch):
    result = types.SimpleNamespace(text=" Serve.", tokens=[
        _token(" S", 0.0, 0.08, 0.9), _token("erve.", 0.08, 0.16, 0.0)])
    fake = _FakeParakeet(monkeypatch, [types.SimpleNamespace(text="", tokens=[]), result])
    recogniser = made(ParakeetMlxRecogniser)
    recogniser.load()

    assert recogniser.hear(numpy.zeros(8000, numpy.float32)) == HeardPiece("Serve.", (
        HeardToken(" S", 0.0, 0.08, math.log(0.9)),
        HeardToken("erve.", 0.08, 0.24, math.log(1e-9))))
    assert fake.calls[-1] == ("generate", ("mel", 8000, "cfg"))


def test_it_takes_half_a_minute_at_once_and_no_prompt():
    assert ParakeetMlxRecogniser.piece_seconds == 30.0
    assert not ParakeetMlxRecogniser.accepts_prompt
