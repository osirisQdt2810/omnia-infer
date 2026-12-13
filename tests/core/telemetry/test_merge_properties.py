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


def test_merged_counters_never_go_down_across_kills_and_recycles():
    """Workers count, are scraped, and are killed or recycled at random (500 cases): what a
    gone worker last showed stays in (``RetiredSums``), so no merged sample ever decreases."""
    from omnia_infer.core.telemetry.merge import RetiredSums

    rng = random.Random(11)
    for _case in range(CASES):
        own, own_counter, own_histogram = _registry()
        retired = RetiredSums()
        workers: list[list] = []  # [registry, counter, histogram, last scrape]
        seen: dict[str, float] = {}
        for _step in range(rng.randint(1, 12)):
            if not workers or rng.random() < 0.3:
                workers.append([*_registry(), None])
            for worker in workers:
                _record(rng, worker[1], worker[2], own_counter, own_histogram)
            if rng.random() < 0.6:  # a scrape: each worker answers, or misses and shows its last
                for worker in workers:
                    if rng.random() < 0.85 or worker[3] is None:
                        worker[3] = MetricFamilies.of(worker[0])
                live = [w[3] for w in workers if w[3] is not None]
                extra = retired.families()
                text = MergedExposition.render(own, live + ([extra] if extra.families else []))
                for key, value in _samples(text).items():
                    assert float(value) >= seen.get(key, 0.0), key
                    seen[key] = float(value)
            if workers and rng.random() < 0.3:  # killed, or recycled: gone either way
                gone = workers.pop(rng.randrange(len(workers)))
                if gone[3] is not None:
                    retired.add(gone[3])
