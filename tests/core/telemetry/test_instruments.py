"""The instruments: a counter per label set, cumulative histogram buckets, and labels checked
at every call."""

from __future__ import annotations

import threading

import pytest

from omnia_infer.core.telemetry.instruments import CallbackGauge, Counter, Histogram


def _counter(labels=("model",)):
    return Counter("c_total", "help", labels, threading.Lock())


class TestCounter:
    def test_each_label_set_counts_on_its_own(self):
        counter = _counter()
        counter.inc(model="a")
        counter.inc(2, model="a")
        counter.inc(model="b")
        assert counter.samples() == [({"model": "a"}, 3.0), ({"model": "b"}, 1.0)]

    def test_without_labels_it_starts_at_zero(self):
        assert _counter(()).samples() == [({}, 0.0)]

    @pytest.mark.parametrize("labels", [{}, {"model": "a", "mode": "gpu"}, {"mode": "gpu"}])
    def test_a_missing_or_unknown_label_is_a_value_error(self, labels):
        with pytest.raises(ValueError, match="takes the labels"):
            _counter().inc(**labels)

    def test_it_never_goes_down(self):
        with pytest.raises(ValueError, match="only goes up"):
            _counter().inc(-1, model="a")


class TestHistogram:
    def test_buckets_are_cumulative_with_a_sum_and_a_count(self):
        histogram = Histogram("h_seconds", "help", ("model",), threading.Lock(),
                              buckets=(0.1, 1, 10))
        for value in (0.05, 0.1, 0.5, 20):
            histogram.observe(value, model="a")
        assert histogram.series() == [
            ("h_seconds_bucket", (("model", "a"), ("le", "0.1")), 2),
            ("h_seconds_bucket", (("model", "a"), ("le", "1.0")), 3),
            ("h_seconds_bucket", (("model", "a"), ("le", "10.0")), 3),
            ("h_seconds_bucket", (("model", "a"), ("le", "+Inf")), 4),
            ("h_seconds_sum", (("model", "a"),), pytest.approx(20.65)),
            ("h_seconds_count", (("model", "a"),), 4),
        ]

    def test_an_unknown_label_is_a_value_error(self):
        histogram = Histogram("h", "help", ("model",), threading.Lock())
        with pytest.raises(ValueError):
            histogram.observe(1.0, stage="x")

    def test_buckets_must_increase(self):
        with pytest.raises(ValueError, match="increasing"):
            Histogram("h", "help", (), threading.Lock(), buckets=(1, 0.5))


def test_a_callback_gauge_reads_its_owner_each_time():
    state = {"n": 1}
    gauge = CallbackGauge("g", "help", ("model",), lambda: [({"model": "a"}, state["n"])])
    assert gauge.series() == [("g", (("model", "a"),), 1.0)]
    state["n"] = 0
    assert gauge.series() == [("g", (("model", "a"),), 0.0)]


def test_a_callback_gauge_sums_rows_under_one_label_set():
    """Prometheus refuses a whole scrape holding one series twice: never render a duplicate."""
    gauge = CallbackGauge("g", "help", ("model",),
                          lambda: [({"model": "b"}, 1), ({"model": "a"}, 2), ({"model": "b"}, 3)])
    assert gauge.series() == [("g", (("model", "a"),), 2.0), ("g", (("model", "b"),), 4.0)]
