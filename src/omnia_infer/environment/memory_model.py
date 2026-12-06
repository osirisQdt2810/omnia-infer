"""``MemoryModel``: 0.5's ``HostMemory`` rule as a value, moved here from ``managed/modes``.

Unified memory (the Mac) splits one pool between every device; discrete memory (a dGPU) gives
each device its own. Judged against CAPACITY, never current use (§2.4): whether a model can
EVER run somewhere does not change by the minute the way free memory does.
"""

from __future__ import annotations

import dataclasses
from typing import Mapping, Optional


@dataclasses.dataclass(frozen=True)
class MemoryModel:
    #: ``unified`` (one pool, shared with the GPU) or ``discrete`` (each device its own).
    kind: str
    ram_mib: int
    #: What each device (by id) may be asked to give a single model; None where unknown (a
    #: Vulkan GPU reports no usable total).
    device_budget_mib: Mapping[str, Optional[int]] = dataclasses.field(default_factory=dict)

    @property
    def cpu_budget_mib(self) -> int:
        """Half of RAM on unified memory (the model shares it with everything else running);
        all but 1 GiB on discrete (the OS and the gateway itself)."""
        return self.ram_mib // 2 if self.kind == "unified" else max(0, self.ram_mib - 1024)

    def budget_for(self, device_id: str) -> Optional[int]:
        return self.device_budget_mib.get(device_id)
