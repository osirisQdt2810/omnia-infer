"""``Percentiles`` and ``BenchSummary``: linear interpolation against hand values; goodput only
with an SLO; nothing measured; the error tally."""

from __future__ import annotations

import pytest

from omnia_infer.bootstrap.commands.tools.bench.load.runner import BenchResult
from omnia_infer.bootstrap.commands.tools.bench.load.timing import RequestTiming
from omnia_infer.bootstrap.commands.tools.bench.plan import Slo
from omnia_infer.bootstrap.commands.tools.bench.results.summary import (
    BenchSummary,
    Overhead,
    Percentiles,
)


def test_percentiles_interpolate_linearly():
    assert Percentiles.of([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]) == {
        "p50": 5.5, "p90": 9.1, "p99": 9.91, "mean": 5.5}
    assert Percentiles.of([3.0]) == {"p50": 3.0, "p90": 3.0, "p99": 3.0, "mean": 3.0}
    assert Percentiles.of([]) == {"p50": None, "p90": None, "p99": None, "mean": None}


def _ok(started, ttft, ended, tokens, gaps=()):
    return RequestTiming("r", "", True, 200, "", started, started + ttft, ended, tokens,
                         tuple(gaps))


def _failed(error):
    return RequestTiming("r", "", False, 503, error, 0.0, None, 0.5, 0, ())


RESULT = BenchResult(timings=(_ok(0.0, 0.1, 1.1, 11, [0.1] * 10),
                              _ok(1.0, 0.3, 3.3, 11, [0.3] * 10),
                              _failed("queue_full"), _failed("queue_full"),
                              _failed("model_not_ready")),
                     started=0.0, ended=4.0, interrupted=False)


def test_the_counts_the_errors_and_the_rates():
    data = BenchSummary.of(RESULT, Slo()).to_json()
    assert data["requests"] == {"completed": 2, "failed": 3,
                                "errors": {"model_not_ready": 1, "queue_full": 2}}
    assert data["duration_s"] == 3.3 and data["output_tokens"] == 22
    assert data["throughput"] == {"output_tokens_per_s": round(22 / 3.3, 3),
                                  "requests_per_s": round(2 / 3.3, 3)}
    assert data["ttft_ms"]["p50"] == 200.0 and data["tpot_ms"]["mean"] == 150.0
    assert data["itl_ms"]["p50"] == 200.0 and data["e2e_ms"]["p90"] == 2180.0
    assert data["goodput"] is None and data["interrupted"] is False


def test_goodput_counts_the_requests_within_the_slo():
    data = BenchSummary.of(RESULT, Slo(ttft_ms=200)).to_json()
    assert data["goodput"] == {"requests_per_s": round(1 / 3.3, 3), "slo_met": 1,
                               "slo": {"ttft_ms": 200, "tpot_ms": None}}


def test_nothing_measured_is_zeros_and_nones():
    empty = BenchResult(timings=(), started=0.0, ended=2.0, interrupted=True)
    data = BenchSummary.of(empty, Slo(tpot_ms=50)).to_json()
    assert data["requests"] == {"completed": 0, "failed": 0, "errors": {}}
    assert data["duration_s"] == 2.0 and data["ttft_ms"]["p50"] is None
    assert data["throughput"]["requests_per_s"] == 0.0 and data["interrupted"] is True
    assert data["goodput"]["slo_met"] == 0


def test_the_text_table_names_each_number():
    text = BenchSummary.of(RESULT, Slo(ttft_ms=200)).text()
    assert "2 completed, 3 failed" in text and "TTFT ms" in text and "tok/s" in text
    assert "goodput" in text and "1/2 met TTFT <= 200 ms" in text
    assert "queue_full 2" in text


class TestOverhead:
    @staticmethod
    def _summary(ttft, e2e):
        return BenchSummary(completed=len(ttft), failed=0, errors={}, duration_s=1.0,
                            ttft=list(ttft), tpot=[], itl=[], e2e=list(e2e), output_tokens=0,
                            slo=Slo(), slo_met=0, interrupted=False)

    def test_what_the_gateway_adds_and_the_trigger(self):
        base = self._summary([10.0] * 99 + [20.0], [100.0] * 100)
        small = Overhead.of(base, self._summary([10.5] * 99 + [21.0], [101.0] * 100))
        assert (small.ttft_p50_ms, small.ttft_p99_ms, small.e2e_p99_ms) == (0.5, 0.505, 1.0)
        assert not small.trigger_met and 0 < small.share_of_p99_ttft < 0.1
        large = Overhead.of(base, self._summary([30.0] * 100, [130.0] * 100))
        assert large.trigger_met and large.to_json()["trigger_met"] is True
        assert "trigger met" in large.text()

    def test_a_run_with_nothing_measured_cannot_be_compared(self):
        with pytest.raises(ValueError):
            Overhead.of(self._summary([], []), self._summary([1.0], [2.0]))


def test_the_cache_hit_rate_is_the_cached_share_of_the_prompts_that_say():
    from omnia_infer.bootstrap.commands.tools.bench.results.summary import BenchSummary

    assert BenchSummary._hit_rate([]) is None
    said = [type("T", (), {"prompt_tokens": p, "cached_tokens": c})()
            for p, c in ((100, 50), (100, None), (300, 250), (0, 0))]
    assert BenchSummary._hit_rate(said) == 0.75
