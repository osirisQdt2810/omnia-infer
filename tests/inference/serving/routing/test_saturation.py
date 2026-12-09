"""``SaturationDetector``: saturated only when EVERY candidate has its threshold of requests
waiting; ``shadow`` counts, ``enforce`` refuses, ``off`` says nothing; logged once a window."""

from __future__ import annotations

import logging

import pytest

from omnia_infer.core.errors import ConfigError
from omnia_infer.inference.serving.routing.base import Candidate
from omnia_infer.inference.serving.routing.saturation import Saturated, SaturationDetector


def _waiting(*counts):
    return [Candidate(f"r{i}/1", load=12 + n, waiting=n, limit=12)
            for i, n in enumerate(counts)]


@pytest.mark.parametrize("mode, verdict", [("off", None), ("shadow", "shadow"),
                                           ("enforce", "refused")])
def test_each_mode_when_every_candidate_is_over(mode, verdict):
    assert SaturationDetector(mode, waiting=8).verdict(_waiting(8, 9)) == verdict


def test_one_candidate_below_or_none_at_all_is_not_saturated():
    detector = SaturationDetector("enforce", waiting=8)
    assert detector.verdict(_waiting(8, 7)) is None
    assert detector.verdict([]) is None


def test_an_unknown_mode_is_a_config_error():
    with pytest.raises(ConfigError, match="saturation must be one of"):
        SaturationDetector("on")


def test_the_log_is_throttled_to_one_line_a_window(caplog):
    now = [0.0]
    detector = SaturationDetector("shadow", waiting=1, model="m", clock=lambda: now[0])
    with caplog.at_level(logging.INFO, logger="omnia_infer.inference.serving.routing"):
        for _ in range(3):
            detector.verdict(_waiting(1, 1))
        now[0] += SaturationDetector.log_every_seconds
        detector.verdict(_waiting(1, 1))
    lines = [r.getMessage() for r in caplog.records]
    assert len(lines) == 2
    assert "[m] saturated" in lines[0] and "1 time(s)" in lines[0]
    assert "4 time(s)" in lines[1]


def test_saturated_carries_its_retry_after():
    assert Saturated("full").retry_after == 5
    assert Saturated("full", retry_after=2).retry_after == 2
