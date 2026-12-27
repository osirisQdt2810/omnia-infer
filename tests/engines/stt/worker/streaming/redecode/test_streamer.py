"""``RedecodeStreamer``: the whole utterance decoded again once enough new audio has come."""

from __future__ import annotations

import numpy

from omnia_infer.engines.stt.worker.streaming.redecode.streamer import RedecodeStreamer
from omnia_infer.engines.stt.worker.transcript_rows import RecognisedInfo, RecognisedSegment


class _Recogniser:
    def __init__(self):
        self.calls = []

    def recognise(self, samples, request):
        self.calls.append((len(samples), request))
        segment = RecognisedSegment(id=0, seek=0, start=0.0, end=1.0,
                                    text=f" {len(samples)} heard ", tokens=(),
                                    temperature=0.0, avg_logprob=None, compression_ratio=0.0,
                                    no_speech_prob=0.0, words=())
        return type("R", (), {"segments": (segment,), "info": RecognisedInfo("en", 1.0)})()


def test_it_decodes_everything_so_far_at_most_once_per_interval():
    recogniser = _Recogniser()
    streamer = RedecodeStreamer(recogniser, interval=0.25, language="en")

    first = streamer.feed(numpy.zeros(3200, numpy.float32))
    second = streamer.feed(numpy.zeros(1600, numpy.float32))
    third = streamer.feed(numpy.zeros(3200, numpy.float32))

    assert first == ""
    assert second == "4800 heard"
    assert third == "4800 heard"
    assert [n for n, _ in recogniser.calls] == [4800]
    request = recogniser.calls[0][1]
    assert request.language == "en" and not request.vad and request.initial_prompt is None
    assert streamer.feed(numpy.zeros(1000, numpy.float32)) == "9000 heard"
    streamer.close()
