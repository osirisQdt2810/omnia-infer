"""``ParakeetMlxStreamer``: parakeet-mlx's cache-aware stream, its attention switched to the
local kind for each chunk only, its tokens joined; and "auto" does not pick it, as the 1.5 bench
measured."""

from __future__ import annotations

import sys
import types

import numpy

from omnia_infer.engines.stt.backends.parakeet_mlx.worker.recogniser import ParakeetMlxRecogniser
from omnia_infer.engines.stt.backends.parakeet_mlx.worker.streamer import ParakeetMlxStreamer
from tests.engines.stt.recognisers import made


def _token(text):
    return types.SimpleNamespace(text=text, start=0.0, duration=0.08, confidence=1.0)


class _Stream:
    def __init__(self, calls):
        self.calls = calls
        self.finalized_tokens = []
        self.draft_tokens = []

    def add_audio(self, array):
        self.calls.append(("add", array))
        self.finalized_tokens = [_token(" How")]
        self.draft_tokens = [_token(" do")]


def _install(monkeypatch, calls):
    core = types.ModuleType("mlx.core")
    core.array = lambda samples: ("array", len(samples))
    core.clear_cache = lambda: calls.append(("clear",))
    mlx = types.ModuleType("mlx")
    mlx.core = core
    monkeypatch.setitem(sys.modules, "mlx", mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", core)

    class _Encoder:
        def set_attention_model(self, name, context=None):
            calls.append(("attention", name, context))

    class _Model:
        encoder = _Encoder()

        def transcribe_stream(self, context_size, keep_original_attention):
            calls.append(("stream", context_size, keep_original_attention))
            return _Stream(calls)

    return _Model()


def test_each_chunk_switches_the_attention_for_itself_only(monkeypatch):
    calls: list = []
    recogniser = made(ParakeetMlxRecogniser)
    recogniser._model = _install(monkeypatch, calls)

    streamer = recogniser.native_streamer("en")
    text = streamer.feed(numpy.zeros(5120, numpy.float32))
    streamer.close()

    assert isinstance(streamer, ParakeetMlxStreamer) and text == "How do"
    assert calls == [("stream", (256, 256), True),
                     ("attention", "rel_pos_local_attn", (256, 256)), ("add", ("array", 5120)),
                     ("attention", "rel_pos", None), ("clear",)]


def test_auto_streams_parakeet_on_mlx_by_decoding_again():
    assert ParakeetMlxRecogniser.auto_streamer == "redecode"
