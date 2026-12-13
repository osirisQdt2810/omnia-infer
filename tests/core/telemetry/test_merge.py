"""``MergedExposition``: the supervisor's ``/metrics``, every gateway worker's registry summed
into its own (0.18)."""

from __future__ import annotations

import math

from omnia_infer.core.telemetry import MetricRegistry
from omnia_infer.core.telemetry.merge import (
    Label,
    MergedExposition,
    MetricFamilies,
    MetricFamily,
    MetricSample,
)


def _registry(requests: float = 0.0, *, build_info: bool = True) -> MetricRegistry:
    registry = MetricRegistry()
    if build_info:
        registry.gauge("omnia_infer_build_info", "The gateway's version.", ("version",),
                       lambda: [({"version": "0.18.0"}, 1.0)])
    counter = registry.counter("omnia_infer_requests_total", "Requests answered.", ("status",))
    if requests:
        counter.inc(requests, status="200")
    histogram = registry.histogram("omnia_infer_request_seconds", "Seconds.", (),
                                   buckets=(0.1, 1.0))
    histogram.observe(0.05)
    return registry


def test_with_no_others_it_is_the_registrys_own_text():
    own = _registry(3)
    assert MergedExposition.render(own, []) == own.render()


def test_counters_histograms_and_gauges_add_up_by_name_and_labels():
    own = _registry(3)
    workers = [MetricFamilies.of(_registry(2, build_info=False)),
               MetricFamilies.of(_registry(5, build_info=False))]
    text = MergedExposition.render(own, workers)
    assert 'omnia_infer_requests_total{status="200"} 10.0' in text
    assert 'omnia_infer_request_seconds_bucket{le="0.1"} 3.0' in text
    assert "omnia_infer_request_seconds_count 3.0" in text
    assert 'omnia_infer_build_info{version="0.18.0"} 1.0' in text  # the workers carry none
    assert text.index("omnia_infer_build_info") < text.index("omnia_infer_requests_total")


def test_a_family_only_a_worker_has_comes_after_the_supervisors_own():
    worker = MetricFamilies((MetricFamily("omnia_infer_gateway_admit_seconds_total", "Admits.",
                                          "counter", (MetricSample(
                                              "omnia_infer_gateway_admit_seconds_total",
                                              (Label("process", "gw-0"),), 2.0),)),))
    text = MergedExposition.render(_registry(1), [worker, worker])
    assert text.endswith("# TYPE omnia_infer_gateway_admit_seconds_total counter\n"
                         'omnia_infer_gateway_admit_seconds_total{process="gw-0"} 4.0\n')


def test_a_sample_a_worker_has_alone_joins_its_family_after_the_own_ones():
    other = _registry(0, build_info=False)
    other.counter("x_total", "x", ("a",))  # made, never recorded: no sample
    families = MetricFamilies.of(other)
    counter = next(f for f in families.families if f.name == "omnia_infer_requests_total")
    worker = MetricFamilies((MetricFamily(counter.name, counter.help, counter.kind, (
        MetricSample(counter.name, (Label("status", "503"),), 1.0),)),))
    text = MergedExposition.render(_registry(1), [worker])
    assert ('omnia_infer_requests_total{status="200"} 1.0\n'
            'omnia_infer_requests_total{status="503"} 1.0\n') in text


def test_a_non_finite_sample_does_not_travel():
    registry = MetricRegistry()
    registry.gauge("g", "g", ("k",), lambda: [({"k": "a"}, math.nan), ({"k": "b"}, 1.0)])
    [family] = MetricFamilies.of(registry).families
    assert [s.labels for s in family.samples] == [(Label("k", "b"),)]


def test_retired_sums_keep_counters_and_histograms_but_not_gauges():
    from omnia_infer.core.telemetry.merge import RetiredSums

    registry = MetricRegistry()
    registry.counter("c_total", "c", ("route",)).inc(route="/a")
    registry.histogram("h_seconds", "h", buckets=(1.0,)).observe(0.5)
    registry.gauge("g", "g", (), lambda: [({}, 7.0)])
    retired = RetiredSums()
    assert retired.families().families == ()
    retired.add(MetricFamilies.of(registry))
    retired.add(MetricFamilies.of(registry))  # a second worker ended with the same counts
    text = MergedExposition.render(MetricRegistry(), [retired.families()])
    assert 'c_total{route="/a"} 2.0' in text and "h_seconds_count 2.0" in text
    assert "\ng " not in text and not text.startswith("g ")
