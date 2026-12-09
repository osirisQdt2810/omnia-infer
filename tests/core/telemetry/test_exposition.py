"""``MetricRegistry.render()``: Prometheus text 0.0.4, in registration order, label sets sorted
and escaped; one name once; exact totals under threads."""

from __future__ import annotations

import threading

import pytest

from omnia_infer.core.telemetry.exposition import CONTENT_TYPE, MetricRegistry


def test_the_golden_text():
    registry = MetricRegistry()
    requests = registry.counter("x_requests_total", "Requests.\nBy route.", ("route", "status"))
    waits = registry.histogram("x_wait_seconds", 'Waits "quoted".', ("stage",), buckets=(1, 5))
    registry.gauge("x_build_info", "Build.", ("version",), lambda: [({"version": "9"}, 1)])
    requests.inc(route='/a"b', status="200")
    requests.inc(route="/a\\b\n", status="200")
    waits.observe(2, stage="load")
    assert registry.render() == (
        "# HELP x_requests_total Requests.\\nBy route.\n"
        "# TYPE x_requests_total counter\n"
        'x_requests_total{route="/a\\"b",status="200"} 1.0\n'
        'x_requests_total{route="/a\\\\b\\n",status="200"} 1.0\n'
        '# HELP x_wait_seconds Waits "quoted".\n'
        "# TYPE x_wait_seconds histogram\n"
        'x_wait_seconds_bucket{stage="load",le="1.0"} 0.0\n'
        'x_wait_seconds_bucket{stage="load",le="5.0"} 1.0\n'
        'x_wait_seconds_bucket{stage="load",le="+Inf"} 1.0\n'
        'x_wait_seconds_sum{stage="load"} 2.0\n'
        'x_wait_seconds_count{stage="load"} 1.0\n'
        "# HELP x_build_info Build.\n"
        "# TYPE x_build_info gauge\n"
        'x_build_info{version="9"} 1.0\n')


def test_label_sets_are_sorted():
    registry = MetricRegistry()
    counter = registry.counter("c_total", "h", ("model",))
    for model in ("b", "a", "c"):
        counter.inc(model=model)
    lines = [line for line in registry.render().splitlines() if not line.startswith("#")]
    assert lines == ['c_total{model="a"} 1.0', 'c_total{model="b"} 1.0', 'c_total{model="c"} 1.0']


def test_a_name_is_taken_once():
    registry = MetricRegistry()
    registry.counter("c_total", "h")
    with pytest.raises(ValueError, match="already exists"):
        registry.histogram("c_total", "h")
    with pytest.raises(ValueError, match="already exists"):
        registry.gauge("c_total", "h", (), lambda: [])


def test_a_callback_gauge_is_read_at_render():
    registry = MetricRegistry()
    rows = []
    registry.gauge("g", "h", ("model",), lambda: rows)
    assert 'g{model="a"}' not in registry.render()
    rows.append(({"model": "a"}, 3))
    assert 'g{model="a"} 3.0' in registry.render()


def test_not_a_number_and_the_infinities_render_as_prometheus_spells_them():
    registry = MetricRegistry()
    registry.gauge("g", "h", ("v",), lambda: [({"v": "nan"}, float("nan")),
                                              ({"v": "pos"}, float("inf")),
                                              ({"v": "neg"}, float("-inf"))])
    text = registry.render()
    assert 'g{v="nan"} NaN' in text and 'g{v="pos"} +Inf' in text and 'g{v="neg"} -Inf' in text


def test_eight_threads_count_exactly():
    registry = MetricRegistry()
    counter = registry.counter("c_total", "h", ("model",))

    def bump():
        for _ in range(1000):
            counter.inc(model="a")

    threads = [threading.Thread(target=bump) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert counter.samples() == [({"model": "a"}, 8000.0)]


def test_an_empty_registry_renders_nothing_and_the_type_is_prometheus_text():
    assert MetricRegistry().render() == ""
    assert CONTENT_TYPE == "text/plain; version=0.0.4; charset=utf-8"
