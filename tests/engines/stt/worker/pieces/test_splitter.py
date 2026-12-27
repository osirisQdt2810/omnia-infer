"""``SilenceSplitter``: where a long recording is cut."""

from __future__ import annotations

import pytest

from omnia_infer.engines.stt.worker.audio import SAMPLE_RATE
from omnia_infer.engines.stt.worker.pieces.splitter import SilenceSplitter


class TestSilenceSplitter:
    def test_a_short_take_is_one_piece(self):
        numpy = pytest.importorskip("numpy")
        samples = numpy.ones(SAMPLE_RATE * 3, numpy.float32)
        assert [(o, len(p)) for o, p in SilenceSplitter(10).pieces(samples)] == [
            (0, SAMPLE_RATE * 3)]

    def test_an_empty_take_is_one_empty_piece(self):
        numpy = pytest.importorskip("numpy")
        assert [len(p) for _, p in SilenceSplitter(10).pieces(numpy.zeros(0))] == [0]

    def test_a_long_take_is_cut_at_its_quietest_moment_before_the_limit(self):
        numpy = pytest.importorskip("numpy")
        samples = numpy.ones(SAMPLE_RATE * 25, numpy.float32)
        quiet = int(SAMPLE_RATE * 8.5)
        samples[quiet:quiet + 320] = 0.0  # 20 ms of silence, 1.5 s before the 10 s limit

        pieces = list(SilenceSplitter(10, search_seconds=5).pieces(samples))

        assert pieces[0][0] == 0 and quiet <= len(pieces[0][1]) <= quiet + 320
        assert all(len(p) <= SAMPLE_RATE * 10 for _, p in pieces)
        assert sum(len(p) for _, p in pieces) == len(samples)
        assert [o for o, _ in pieces] == [0, len(pieces[0][1]),
                                          len(pieces[0][1]) + len(pieces[1][1])]

    def test_the_limit_must_be_positive(self):
        with pytest.raises(ValueError, match="max_seconds"):
            SilenceSplitter(0)
