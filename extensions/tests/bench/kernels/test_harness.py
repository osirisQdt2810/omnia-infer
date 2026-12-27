"""``bench/kernels/harness.py``: the two sides run in turns after a warm-up that is not counted, and
a candidate passes when it is no slower than the stock ops plus two of their own standard
deviations."""

from __future__ import annotations

import pytest
from bench.kernels.harness import Command, Comparison, Harness


class _Scripted(Harness):
    """A harness whose clock reads from each side's own list."""

    def __init__(self, runs: int) -> None:
        self.runs, self.calls, self.order = runs, 1, []

    def _wake(self):
        self.order.append("wake")

    def _time(self, side):
        self.order.append(side.__name__)
        return side()


def test_the_sides_take_turns_after_a_warm_up_that_does_not_count():
    readings = {"stock": iter([99.0, 10.0, 12.0]), "fused": iter([99.0, 8.0, 9.0])}

    def stock():
        return next(readings["stock"])

    def fused():
        return next(readings["fused"])

    harness = _Scripted(runs=2)
    found = harness.compare(stock, fused)

    assert harness.order == ["stock", "fused", "wake", *["stock", "fused"] * 2]
    assert (found.baseline, found.candidate) == ([10.0, 12.0], [8.0, 9.0])


@pytest.mark.parametrize("candidate, passed", [([9.0, 9.0], True), ([13.0, 13.8], True),
                                               ([14.0, 14.0], False)])
def test_a_candidate_passes_within_two_of_the_stock_s_standard_deviations(candidate, passed):
    found = Comparison(baseline=[10.0, 12.0], candidate=candidate)

    assert round(found.margin, 2) == 2.83
    assert found.passed is passed


def test_the_speed_up_is_stock_over_candidate():
    assert Comparison([10.0, 10.0], [8.0, 8.0]).speedup == 1.25


def test_one_run_gives_no_margin_and_is_refused(capsys):
    with pytest.raises(SystemExit):
        Command("x").parse(["--runs", "1"])
    assert "--runs is at least 2" in capsys.readouterr().err


def test_the_result_is_printed_written_and_decides_the_exit_code(tmp_path, capsys):
    out = tmp_path / "result.json"

    assert Command.finish({"op": "x", "passed": False}, str(out)) == 1
    assert Command.finish({"op": "x", "passed": True}, None) == 0
    assert out.read_text() == '{\n "op": "x",\n "passed": false\n}\n'
    assert capsys.readouterr().out.count('"op": "x"') == 2
