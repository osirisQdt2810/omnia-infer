"""``CalibrationBook``: ``state/calibration.json``, what calibration measured on this machine
(1.1, D40): for each engine, mode and device, the share of the roofline a decode reached.

One entry per ``(engine, mode, device)``, the latest measurement replacing the one before. A
file written by a later version keeps whatever it does not know; a missing, unreadable or
older-shaped file reads as empty (every estimate falls back to its prior until the next
calibration).

Holds: ``Calibration``, ``CalibrationBook``.
"""

from __future__ import annotations

import dataclasses
import json
import os
import time
from pathlib import Path
from typing import Optional

#: The file's own shape; one with no ``version``, or a lower one, is read as empty.
_VERSION = 1


@dataclasses.dataclass(frozen=True)
class Calibration:
    """One measurement: the decode rate it saw, the roofline at efficiency 1 it divided by,
    the model it loaded, and when."""

    measured_tps: float
    estimated_tps: float
    model_id: str
    measured_at: str

    @property
    def efficiency(self) -> Optional[float]:
        """``measured / estimated``; None for a meaningless entry."""
        if self.estimated_tps <= 0 or self.measured_tps <= 0:
            return None
        return self.measured_tps / self.estimated_tps


class CalibrationBook:
    def __init__(self, path: Path) -> None:
        self.path = path
        #: The last read, by the file's ``(mtime_ns, size)``: a listing asks once per model and
        #: mode, and the file changes only when a calibration ends.
        self._cache: tuple[Optional[tuple[int, int]], dict[str, Calibration]] = (None, {})

    @staticmethod
    def key(engine: str, mode: str, device: str) -> str:
        return f"{engine}|{mode}|{device}"

    def read(self) -> dict[str, Calibration]:
        try:
            stat = self.path.stat()
        except OSError:
            return {}
        stamp = (stat.st_mtime_ns, stat.st_size)
        if self._cache[0] != stamp:
            self._cache = (stamp, self._parse())
        return dict(self._cache[1])

    def _parse(self) -> dict[str, Calibration]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(data, dict) or not isinstance(data.get("version"), int) \
                or data["version"] < _VERSION or not isinstance(data.get("entries"), dict):
            return {}
        entries = {}
        for key, entry in data["entries"].items():
            try:
                entries[key] = Calibration(float(entry["measured_tps"]),
                                           float(entry["estimated_tps"]),
                                           str(entry.get("model_id", "")),
                                           str(entry.get("measured_at", "")))
            except (KeyError, TypeError, ValueError):
                continue  # one bad entry costs only itself
        return entries

    def efficiency(self, engine: str, mode: str, device: str) -> Optional[float]:
        """The share of the roofline ``engine`` reached in ``mode`` on ``device``; None when
        it was never measured."""
        entry = self.read().get(self.key(engine, mode, device))
        return entry.efficiency if entry is not None else None

    def record(self, engine: str, mode: str, device: str, *, measured_tps: float,
               estimated_tps: float, model_id: str) -> None:
        """``estimated_tps``: the roofline at efficiency 1 for the model measured
        (``SpeedEstimator.ideal``), so ``measured / estimated`` is the efficiency."""
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raw = {}
        if not isinstance(raw, dict) or not isinstance(raw.get("entries"), dict) \
                or not isinstance(raw.get("version"), int) or raw["version"] < _VERSION:
            raw = {"version": _VERSION, "entries": {}}
        raw["entries"][self.key(engine, mode, device)] = {
            "measured_tps": round(measured_tps, 3), "estimated_tps": round(estimated_tps, 3),
            "model_id": model_id, "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        self._write(raw)

    def _write(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.path)
