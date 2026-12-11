"""``MergedExposition``'s property over seeded random recordings (500 cases): merging k
registries renders what one registry that recorded the union renders."""

from __future__ import annotations

import random

from omnia_infer.core.telemetry import MetricRegistry
from omnia_infer.core.telemetry.merge import MergedExposition, MetricFamilies

CASES = 500
ROUTES = ("/v1/chat/completions", "/v1/embeddings", "/metrics")


def _registry() -> tuple[MetricRegistry, object, object]:
    registry = MetricRegistry()
    counter = registry.counter("requests_total", "r", ("route", "status"))
    histogram = registry.histogram("request_seconds", "s", ("route",), buckets=(0.1, 0.5, 2.0))
    return registry, counter, histogram


def _record(rng: random.Random, counter, histogram, union_counter, union_histogram) -> None:
    for _ in range(rng.randint(0, 6)):
        route, status = rng.choice(ROUTES), rng.choice(("200", "503"))
        counter.inc(route=route, status=status)
        union_counter.inc(route=route, status=status)
        seconds = rng.choice((0.0625, 0.25, 1.0, 4.0))  # binary-exact: any sum is exact
        histogram.observe(seconds, route=route)
        union_histogram.observe(seconds, route=route)


def _samples(text: str) -> dict[str, str]:
    return dict(line.rsplit(" ", 1) for line in text.splitlines() if not line.startswith("#"))


def test_merging_k_registries_equals_one_that_recorded_the_union():
    rng = random.Random(7)
    for _case in range(CASES):
        union, union_counter, union_histogram = _registry()
        own, own_counter, own_histogram = _registry()
        _record(rng, own_counter, own_histogram, union_counter, union_histogram)
        others = []
        for _worker in range(rng.randint(0, 4)):
            registry, counter, histogram = _registry()
            _record(rng, counter, histogram, union_counter, union_histogram)
            others.append(MetricFamilies.of(registry))
        assert _samples(MergedExposition.render(own, others)) == _samples(union.render())
