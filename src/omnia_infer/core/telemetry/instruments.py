"""The metric instruments a :class:`~omnia_infer.core.telemetry.exposition.MetricRegistry`
owns, each a family of series keyed by its label values.

Holds: ``Counter`` (only goes up), ``Histogram`` (cumulative buckets, a sum and a count) and
``CallbackGauge`` (read when it is rendered, never set).

Label values are validated at the call: every declared label, and no other, or ``ValueError``
(a programming error, which the tests reach at every call site).
"""

from __future__ import annotations

import bisect
import threading
from typing import Callable, ClassVar, Iterable, Mapping

#: One rendered sample: its full name (``_bucket``/``_sum``/``_count`` included), its labels in
#: order, and its value.
Sample = tuple[str, tuple[tuple[str, str], ...], float]


def _key(name: str, declared: tuple[str, ...], labels: Mapping[str, str]) -> tuple[str, ...]:
    """``labels``' values in ``declared`` order.

    Raises:
        ValueError: a declared label is missing, or one is not declared.
    """
    if set(labels) != set(declared):
        raise ValueError(f"{name} takes the labels {list(declared)}, not {sorted(labels)}")
    return tuple(str(labels[label]) for label in declared)


class Counter:
    """A value per label set that only goes up: requests, loads, refusals."""

    kind: ClassVar[str] = "counter"

    def __init__(self, name: str, help: str, labels: tuple[str, ...],  # noqa: A002
                 lock: threading.Lock) -> None:
        self.name = name
        self.help = help
        self.labels = labels
        self._lock = lock
        self._values: dict[tuple[str, ...], float] = {} if labels else {(): 0.0}

    def inc(self, amount: float = 1.0, **labels: str) -> None:
        """Add ``amount`` (0 or more) to the series ``labels`` names.

        Raises:
            ValueError: the labels are not the declared ones, or ``amount`` is negative.
        """
        key = _key(self.name, self.labels, labels)
        if amount < 0:
            raise ValueError(f"{self.name} only goes up, not by {amount}")
        with self._lock:
            self._values[key] = self._values.get(key, 0.0) + amount

    def samples(self) -> list[tuple[dict[str, str], float]]:
        """Every series so far, as ``(labels, value)``, sorted by label values."""
        with self._lock:
            items = sorted(self._values.items())
        return [(dict(zip(self.labels, key, strict=True)), value) for key, value in items]

    def series(self) -> list[Sample]:
        return [(self.name, tuple(labels.items()), value) for labels, value in self.samples()]


class Histogram:
    """How often a value fell at or under each bucket bound, per label set; with their sum and
    count. ``LATENCY`` fits request-scale seconds; ``LOADS`` fits model loads."""

    kind: ClassVar[str] = "histogram"
    LATENCY: ClassVar[tuple[float, ...]] = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5,
                                            10, 30, 60, 120, 300, 600)
    LOADS: ClassVar[tuple[float, ...]] = (1, 5, 10, 30, 60, 120, 300, 600, 900)

    def __init__(self, name: str, help: str, labels: tuple[str, ...],  # noqa: A002
                 lock: threading.Lock, buckets: tuple[float, ...] = LATENCY) -> None:
        if list(buckets) != sorted(set(buckets)) or not buckets:
            raise ValueError(f"{name}: buckets must be distinct and increasing")
        self.name = name
        self.help = help
        self.labels = labels
        self.buckets = tuple(float(b) for b in buckets)
        self._lock = lock
        #: label values -> (count per bucket, not cumulative; sum; count)
        self._series: dict[tuple[str, ...], tuple[list[int], float, int]] = {}

    def observe(self, value: float, **labels: str) -> None:
        """Count ``value`` into the series ``labels`` names.

        Raises:
            ValueError: the labels are not the declared ones.
        """
        key = _key(self.name, self.labels, labels)
        index = bisect.bisect_left(self.buckets, value)
        with self._lock:
            counts, total, count = self._series.get(key) or ([0] * len(self.buckets), 0.0, 0)
            if index < len(counts):
                counts[index] += 1
            self._series[key] = (counts, total + value, count + 1)

    def series(self) -> list[Sample]:
        with self._lock:
            items = sorted((key, (list(c), s, n)) for key, (c, s, n) in self._series.items())
        out: list[Sample] = []
        for key, (counts, total, count) in items:
            labels = tuple(zip(self.labels, key, strict=True))
            running = 0
            for bound, here in zip(self.buckets, counts, strict=True):
                running += here
                out.append((f"{self.name}_bucket", (*labels, ("le", repr(bound))), running))
            out.append((f"{self.name}_bucket", (*labels, ("le", "+Inf")), count))
            out.append((f"{self.name}_sum", labels, total))
            out.append((f"{self.name}_count", labels, count))
        return out


class CallbackGauge:
    """A value per label set read from its owner each time it is rendered (requests in flight,
    replicas running): never set, so it can never go stale. Rows ``read()`` gives under one
    label set are summed into one series: a scrape never holds a duplicate, which Prometheus
    would refuse whole."""

    kind: ClassVar[str] = "gauge"

    def __init__(self, name: str, help: str, labels: tuple[str, ...],  # noqa: A002
                 read: Callable[[], Iterable[tuple[Mapping[str, str], float]]]) -> None:
        self.name = name
        self.help = help
        self.labels = labels
        self._read = read

    def series(self) -> list[Sample]:
        totals: dict[tuple[str, ...], float] = {}
        for labels, value in self._read():
            key = _key(self.name, self.labels, labels)
            totals[key] = totals.get(key, 0.0) + float(value)
        return [(self.name, tuple(zip(self.labels, key, strict=True)), value)
                for key, value in sorted(totals.items())]
