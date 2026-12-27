"""``MachineService``: ``GET /admin/machine`` — the probe's report, cached for 30 s."""

from __future__ import annotations

import time
from typing import Optional

from omnia_infer.core.devices import MachineProbe
from omnia_infer.core.devices.machine.report import MachineReport


class MachineService:
    cache_seconds: float = 30.0

    def __init__(self, probe: Optional[MachineProbe] = None) -> None:
        self._probe = probe or MachineProbe()
        self._cached: Optional[MachineReport] = None
        self._cached_at = 0.0

    def report(self) -> MachineReport:
        """Runs real tools (nvidia-smi and the like): call this off the event loop."""
        now = time.monotonic()
        if self._cached is None or now - self._cached_at >= self.cache_seconds:
            self._cached = self._probe.report()
            self._cached_at = now
        return self._cached
