"""``NemoCacheAwareStreamer``: every complete chunk of new feature frames through
``conformer_stream_step`` with the caches and the previous hypothesis, its pre-encode cache
padded at the start; the unsettled tail waits."""

from __future__ import annotations

import numpy

from omnia_infer.engines.stt.backends.nemo.worker.recogniser import NemoRecogniser
from omnia_infer.engines.stt.backends.nemo.worker.streamer import NemoCacheAwareStreamer
from tests.engines.stt.backends.nemo.worker.fakes import FakeNemo


def test_complete_chunks_go_through_with_their_caches(monkeypatch, tmp_path):
    fake = FakeNemo(monkeypatch)
    recogniser = NemoRecogniser(str(tmp_path))
    recogniser._model = fake.model

    streamer = recogniser.streamer("auto")
    first = streamer.feed(numpy.zeros(1600, numpy.float32))   # 11 frames: the 9-frame first
    second = streamer.feed(numpy.zeros(3200, numpy.float32))  # 31: one 16-frame chunk more
    third = streamer.feed(numpy.zeros(3200, numpy.float32))   # 51: one more, a tail waits

    assert isinstance(streamer, NemoCacheAwareStreamer)
    assert fake.model.encoder.contexts == [[70, 1]]
    steps = fake.model.steps
    assert [(s["signal"], s["drop"]) for s in steps] == [(9, 0), (9 + 16, 2), (9 + 16, 2)]
    assert steps[0]["previous"] is None and steps[1]["previous"] == "h1"
    assert (first, second, third) == ("chunk 1", "chunk 2", "chunk 3")
    streamer.close()
