"""One ``/metrics`` over several processes (0.18): each gateway worker's registry travels to the
supervisor as plain data (:class:`MetricFamilies`, ``omnia.gateway.v1``'s ``MetricsSnapshot``),
and the supervisor renders its own registry with every worker's samples summed in
(:class:`MergedExposition`): a counter, a histogram's buckets, sum and count, and a gauge all
add up across processes, so a scrape reads as one gateway's.

A process that ends takes its counters with it; :class:`RetiredSums` keeps what each one last
showed of its counters and histograms (1.0), summed by name and labels, so a merged counter
never goes down when a worker is killed or recycled: only what it counted since the last scrape
is lost.

Holds: ``Label``, ``MetricSample``, ``MetricFamily`` (the wire values), ``MetricFamilies`` (a
registry's families), ``RetiredSums`` and ``MergedExposition``.

A sample that is not a finite number is left out of what travels (proto3 JSON has no NaN).
"""

from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING, Sequence

from omnia_infer.core.telemetry.exposition import Family, MetricRegistry

if TYPE_CHECKING:
    from omnia_infer.core.telemetry.instruments import Sample


@dataclasses.dataclass(frozen=True)
class Label:
    """One label of a sample, in the order its family declares them."""

    name: str = ""
    value: str = ""


@dataclasses.dataclass(frozen=True)
class MetricSample:
    """One sample: its full name (a histogram's ``_bucket``, ``_sum`` or ``_count``), its labels
    and its value."""

    name: str = ""
    labels: tuple[Label, ...] = ()
    value: float = 0.0


@dataclasses.dataclass(frozen=True)
class MetricFamily:
    """One metric: its name, help, kind (``counter``, ``gauge``, ``histogram``) and samples."""

    name: str = ""
    help: str = ""  # noqa: A003 - the field is the proto's
    kind: str = ""
    samples: tuple[MetricSample, ...] = ()


@dataclasses.dataclass(frozen=True)
class MetricFamilies:
    """Every metric of one registry, as plain data."""

    families: tuple[MetricFamily, ...] = ()

    @classmethod
    def of(cls, registry: MetricRegistry) -> MetricFamilies:
        """``registry`` now; its non-finite samples left out."""
        return cls(tuple(
            MetricFamily(name, help_text, kind, tuple(
                MetricSample(sample, tuple(Label(k, v) for k, v in labels), float(value))
                for sample, labels, value in samples if math.isfinite(value)))
            for name, help_text, kind, samples in registry.families()))


class RetiredSums:
    """The counters and histograms of processes that have ended, as each last showed them,
    summed (gauges are left out: an ended process holds nothing). Bounded by the label sets,
    which are bounded by construction."""

    #: The kinds whose samples only go up, and so are kept.
    KEPT = frozenset({"counter", "histogram"})

    def __init__(self) -> None:
        self._families: dict[str, tuple[str, str, dict[tuple, float]]] = {}

    def add(self, last: MetricFamilies) -> None:
        """An ended process's last families, summed in."""
        for family in last.families:
            if family.kind not in self.KEPT:
                continue
            into = self._families.setdefault(family.name, (family.help, family.kind, {}))[2]
            for sample in family.samples:
                key = (sample.name, sample.labels)
                into[key] = into.get(key, 0.0) + sample.value

    def families(self) -> MetricFamilies:
        """What is kept, as one more process's families (none: empty)."""
        return MetricFamilies(tuple(
            MetricFamily(name, help_text, kind, tuple(
                MetricSample(sample, labels, value)
                for (sample, labels), value in samples.items()))
            for name, (help_text, kind, samples) in self._families.items()))


class MergedExposition:
    """The supervisor's ``/metrics``: its own registry, every worker's summed in."""

    @staticmethod
    def render(own: MetricRegistry, others: Sequence[MetricFamilies]) -> str:
        """``own``'s families in their order, each sample summed with the others' of the same
        name and labels (and their samples ``own`` has not, after its own); then the families
        only the others have, in the order first seen. With no others, ``own.render()``."""
        merged: dict[str, tuple[str, str, dict[tuple, float]]] = {}
        for name, help_text, kind, samples in own.families():
            merged[name] = (help_text, kind, MergedExposition._keyed(samples))
        for registry in others:
            for family in registry.families:
                if family.name not in merged:
                    merged[family.name] = (family.help, family.kind, {})
                into = merged[family.name][2]
                for sample in family.samples:
                    key = (sample.name, tuple((label.name, label.value)
                                              for label in sample.labels))
                    into[key] = into.get(key, 0.0) + sample.value
        families: list[Family] = [
            (name, help_text, kind, [(sample, labels, value)
                                     for (sample, labels), value in samples.items()])
            for name, (help_text, kind, samples) in merged.items()]
        return MetricRegistry.text(families)

    @staticmethod
    def _keyed(samples: Sequence["Sample"]) -> dict[tuple, float]:
        return {(name, labels): value for name, labels, value in samples}
