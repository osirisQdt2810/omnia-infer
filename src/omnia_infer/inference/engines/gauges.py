"""Engine gauges: where an engine publishes one replica's load, and that load read in one shape
(§6.5's ``metrics`` capability, D12: the agent normalises, the coordinator never learns an
engine's own format).

Holds: ``EngineLoad`` (one replica's load, normalised), ``EngineGauges`` (where an engine
publishes it, under which names, and how it is read).

Two formats, chosen from a table, never by an engine's name: ``prometheus`` text (vLLM's
``/metrics``) and ``slots``, llama.cpp's ``/slots`` JSON list. Reading never raises: what
cannot be read is unknown (None), never zero. These are the engine's own figures, a second
signal beside the load the gateway counts itself (D11); they never feed ``ServingMetrics``.
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
from typing import Callable, Optional

#: One Prometheus sample line: its name, its labels (a quoted value may hold spaces, braces and
#: escaped quotes), then its value; a timestamp may follow.
_SAMPLE = re.compile(r'^([A-Za-z_:][A-Za-z0-9_:]*)(\{(?:[^"}]|"(?:[^"\\]|\\.)*")*\})?\s+(\S+)')


@dataclasses.dataclass(frozen=True)
class EngineLoad:
    """One replica's load as its engine reports it, normalised (D12). None: the engine does not
    say, which is unknown, never zero."""

    requests_running: Optional[int] = None
    requests_waiting: Optional[int] = None
    #: Share of its KV cache in use, 0..1.
    kv_usage: Optional[float] = None


@dataclasses.dataclass(frozen=True)
class EngineGauges:
    """Where an engine publishes its load and under which names. Plain data, so a launch that
    carries it can cross the agent protocol (D10)."""

    #: The path on the replica's own loopback port; "": it publishes nothing.
    path: str = ""
    #: ``prometheus`` or ``slots``: the reader in :data:`_FORMATS`.
    format: str = ""
    #: Gauge names for each figure, the first one present wins (engine versions rename them).
    running: tuple[str, ...] = ()
    waiting: tuple[str, ...] = ()
    kv_usage: tuple[str, ...] = ()

    @classmethod
    def prometheus(cls, *, running: tuple[str, ...], waiting: tuple[str, ...],
                   kv_usage: tuple[str, ...], path: str = "/metrics") -> EngineGauges:
        """Prometheus text gauges at ``path``: running and waiting are summed over their
        series, KV usage is the largest."""
        return cls(path=path, format="prometheus", running=running, waiting=waiting,
                   kv_usage=kv_usage)

    @classmethod
    def slots(cls, path: str = "/slots") -> EngineGauges:
        """llama.cpp's slot list at ``path``: running is the slots processing; it says nothing
        of waiting requests or of its KV cache."""
        return cls(path=path, format="slots")

    def read(self, body: bytes) -> EngineLoad:
        """``body``, as fetched from :attr:`path`, as an :class:`EngineLoad`. Never raises: an
        unreadable body, an unknown format or a missing name gives None fields."""
        reader = _FORMATS.get(self.format)
        if reader is None or not self.path:
            return EngineLoad()
        try:
            return reader(self, body)
        except (ValueError, TypeError, AttributeError):
            return EngineLoad()


def _prometheus_samples(body: bytes) -> dict[str, list[float]]:
    """Every finite sample value in a Prometheus text body, by metric name."""
    samples: dict[str, list[float]] = {}
    for line in body.decode("utf-8", "replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = _SAMPLE.match(line)
        if match is None:
            continue
        try:
            value = float(match.group(3))
        except ValueError:
            continue
        if math.isfinite(value):
            samples.setdefault(match.group(1), []).append(value)
    return samples


def _first(samples: dict[str, list[float]], names: tuple[str, ...]) -> Optional[list[float]]:
    return next((samples[name] for name in names if name in samples), None)


def _read_prometheus(gauges: EngineGauges, body: bytes) -> EngineLoad:
    samples = _prometheus_samples(body)
    running, waiting = _first(samples, gauges.running), _first(samples, gauges.waiting)
    kv = _first(samples, gauges.kv_usage)
    return EngineLoad(requests_running=round(sum(running)) if running is not None else None,
                      requests_waiting=round(sum(waiting)) if waiting is not None else None,
                      kv_usage=max(kv) if kv else None)


def _read_slots(gauges: EngineGauges, body: bytes) -> EngineLoad:
    slots = json.loads(body)
    if not isinstance(slots, list):
        return EngineLoad()
    return EngineLoad(requests_running=sum(1 for slot in slots
                                           if isinstance(slot, dict) and slot.get("is_processing")))


#: Each format's reader: data, never an ``if engine == ...``.
_FORMATS: dict[str, Callable[[EngineGauges, bytes], EngineLoad]] = {
    "prometheus": _read_prometheus,
    "slots": _read_slots,
}
