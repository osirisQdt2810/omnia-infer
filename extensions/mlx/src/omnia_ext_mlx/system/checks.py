"""Whether the mlx extension may run here: a Metal device, and the mlx it was tested with.

    CheckReport   ``ok``, why not, and the device the dispatcher selects for
    SystemChecks  ``run()``
"""

from __future__ import annotations

import dataclasses
import re
from typing import Optional

from omnia_kernels.core.dispatch import DeviceInfo

from omnia_ext_mlx.patch.guard import VersionGuard


@dataclasses.dataclass(frozen=True)
class CheckReport:
    ok: bool
    #: Why the extension stays off ("" when ``ok``).
    reason: str = ""
    device: DeviceInfo = DeviceInfo("cpu")


class SystemChecks:
    def __init__(self, guard: Optional[VersionGuard] = None) -> None:
        self._guard = guard or VersionGuard("mlx")

    def run(self) -> CheckReport:
        try:
            import mlx.core as mx
        except ImportError as exc:
            return CheckReport(False, f"mlx does not import: {exc}")
        if not mx.metal.is_available():
            return CheckReport(False, "no Metal device")
        have = self._guard.installed()
        if not self._guard.allows(have):
            return CheckReport(False, f"mlx {have or '(unknown)'} is not a version the "
                                      f"extension was tested with "
                                      f"({', '.join(sorted(self._guard.tested))})")
        return CheckReport(True, device=DeviceInfo("metal", self.arch(mx)))

    @staticmethod
    def arch(mx) -> str:
        """The family and generation the op declarations name: ``"Apple M4 Pro"`` as
        ``"apple-m4"``; else the GPU's own architecture (``applegpu_g16g``: the M4's family
        is 16, the M1's 13); ``"any"`` when neither says (a paravirtual device, whose
        declarations then reject the Metal implementations)."""
        info = mx.metal.device_info()
        name = re.match(r"apple\s+(m\d+)", str(info.get("device_name", "")).strip().lower())
        if name:
            return f"apple-{name.group(1)}"
        family = re.match(r"applegpu_g(\d+)", str(info.get("architecture", "")).lower())
        if family and int(family.group(1)) >= 13:
            return f"apple-m{int(family.group(1)) - 12}"
        return "any"
