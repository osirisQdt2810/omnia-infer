"""``MetricRegistry``: every metric of one gateway, rendered as Prometheus text (format 0.0.4).

One ``threading.Lock`` guards every counter and histogram it made; nothing awaits while holding
it, so a value may be recorded from the event loop and from a worker thread alike. A callback
gauge is read when the registry is rendered, on the caller's thread: ``/metrics`` renders on the
event loop, where the state the gauges read lives.
"""

from __future__ import annotations

import math
import threading
from typing import Callable, Iterable, Mapping, Union

from omnia_infer.core.telemetry.instruments import CallbackGauge, Counter, Histogram, Sample

#: The ``Content-Type`` of :meth:`MetricRegistry.render`'s text.
CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"

_Instrument = Union[Counter, Histogram, CallbackGauge]
#: One metric as rendered: its name, help, kind, and samples.
Family = tuple[str, str, str, list[Sample]]


class MetricRegistry:
    """Makes the instruments, each under a name no other holds, and renders them in the order
    they were made."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._metrics: dict[str, _Instrument] = {}

    def counter(self, name: str, help: str,  # noqa: A002
                labels: tuple[str, ...] = ()) -> Counter:
        """A new counter.

        Raises:
            ValueError: ``name`` is taken.
        """
        return self._add(Counter(name, help, labels, self._lock))

    def histogram(self, name: str, help: str, labels: tuple[str, ...] = (),  # noqa: A002
                  buckets: tuple[float, ...] = Histogram.LATENCY) -> Histogram:
        """A new histogram over ``buckets``.

        Raises:
            ValueError: ``name`` is taken.
        """
        return self._add(Histogram(name, help, labels, self._lock, buckets))

    def gauge(self, name: str, help: str, labels: tuple[str, ...],  # noqa: A002
              read: Callable[[], Iterable[tuple[Mapping[str, str], float]]]) -> None:
        """A gauge whose series ``read()`` returns each time the registry is rendered.

        Raises:
            ValueError: ``name`` is taken.
        """
        self._add(CallbackGauge(name, help, labels, read))

    def _add(self, instrument):
        with self._lock:
            if instrument.name in self._metrics:
                raise ValueError(f"a metric named {instrument.name} already exists")
            self._metrics[instrument.name] = instrument
        return instrument

    def render(self) -> str:
        """Every metric: ``# HELP``, ``# TYPE``, then its samples, label sets sorted."""
        return self.text(self.families())

    def families(self) -> list[Family]:
        """Every metric as ``(name, help, kind, samples)``, in the order they were made."""
        with self._lock:
            metrics = list(self._metrics.values())
        return [(metric.name, metric.help, metric.kind, metric.series()) for metric in metrics]

    @classmethod
    def text(cls, families: Iterable[Family]) -> str:
        """``families`` as Prometheus text: ``# HELP``, ``# TYPE``, then each sample."""
        lines: list[str] = []
        for family, help_text, kind, samples in families:
            lines.append(f"# HELP {family} {cls._escape(help_text, quote=False)}")
            lines.append(f"# TYPE {family} {kind}")
            for name, labels, value in samples:
                lines.append(f"{name}{cls._labels(labels)} {cls._number(value)}")
        return "\n".join(lines) + "\n" if lines else ""

    @classmethod
    def _labels(cls, labels: tuple[tuple[str, str], ...]) -> str:
        if not labels:
            return ""
        return "{" + ",".join(f'{key}="{cls._escape(value)}"' for key, value in labels) + "}"

    @staticmethod
    def _escape(text: str, *, quote: bool = True) -> str:
        text = text.replace("\\", "\\\\").replace("\n", "\\n")
        return text.replace('"', '\\"') if quote else text

    @staticmethod
    def _number(value: float) -> str:
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "+Inf" if value > 0 else "-Inf"
        return repr(float(value))
