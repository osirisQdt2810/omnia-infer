"""Segments and words as the reply's rows, and their confidence."""

from __future__ import annotations

import types

from omnia_infer.workers.speech import TranscriptRows


def test_the_mean_confidence_is_held_to_zero_to_one():
    assert TranscriptRows.mean_confidence([]) is None
    assert TranscriptRows.mean_confidence([0.5]) == 1.0
    assert TranscriptRows.mean_confidence([-0.1, -0.3]) == 0.823


def test_a_word_row_is_trimmed_rounded_and_held_to_zero_to_one():
    word = types.SimpleNamespace(word=" B.", start=0.104, end=0.5049, probability=1.2)
    assert TranscriptRows.word(word) == {"word": "B.", "start": 0.1, "end": 0.5,
                                         "probability": 1.0}
