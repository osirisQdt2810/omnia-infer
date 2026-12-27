"""``max_score`` and ``round_robin``: the argmax with ties to the first, and each in turn."""

from __future__ import annotations

from omnia_infer.router.pickers.max_score.picker import MaxScorePicker
from omnia_infer.router.pickers.round_robin.picker import RoundRobinPicker


def test_max_score_takes_the_highest_and_ties_go_to_the_lowest_index():
    picker = MaxScorePicker()
    assert picker.pick([0.2, 0.9, 0.5]) == 1
    assert picker.pick([0.7, 0.3, 0.7]) == 0
    assert picker.pick([0.1, 0.4, 0.4]) == 1
    assert MaxScorePicker.uses_scores


def test_round_robin_cycles_whatever_the_totals():
    picker = RoundRobinPicker()
    assert [picker.pick([0.0, 1.0, 0.0]) for _ in range(5)] == [0, 1, 2, 0, 1]
    assert [picker.pick([0.0, 0.0]) for _ in range(2)] == [1, 0]
    assert not RoundRobinPicker.uses_scores
