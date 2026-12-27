"""Apple Silicon: one device, the unified memory shared by CPU and GPU (Metal / MPS / MLX).

Since 1.2 (D47) the device's ``memory_used_mib`` is the machine's real use, read from the
kernel's own figure of memory available (``kern.memorystatus_level``, the percentage
``memory_pressure`` prints, which counts compressible and inactive memory as reclaimable):
placement then sees the OS, Anki and every CPU-mode replica, never the whole of RAM as room for
the GPU. A level that cannot be read leaves it at 0, as before.
"""

from __future__ import annotations

import platform
import subprocess

from omnia_infer.core.devices import (
    Device,
    DeviceError,
    DeviceProbe,
    Reason,
    Support,
    register_device_probe,
)
from omnia_infer.core.devices.machine.host import Host


@register_device_probe("apple")
class AppleSiliconProbe(DeviceProbe):
    accelerator = "metal"
    priority = 30

    @classmethod
    def available(cls) -> bool:
        return platform.system() == "Darwin" and platform.machine() == "arm64"

    @classmethod
    def support(cls, host: Host) -> Support:
        """Metal on Apple Silicon. An Intel Mac's GPU has no build to run on."""
        if host.system != "macos":
            return Support.absent()
        if host.arch == "arm64":
            return Support.ready("metal")
        return Support.refused(Reason.UNSUPPORTED_HARDWARE,
                               "Intel Macs have no GPU build of llama.cpp; CPU mode only.")

    def list_devices(self) -> list[Device]:
        try:
            total = int(subprocess.run(["sysctl", "-n", "hw.memsize"], check=True,
                                       capture_output=True, text=True, timeout=10).stdout)
            chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], check=True,
                                  capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception as exc:  # noqa: BLE001
            raise DeviceError(f"could not read the Mac's memory: {exc}") from exc
        total_mib = total // (1024 * 1024)
        # A laptop is one person's machine: there is no colleague to protect, so the busy
        # signals do not apply and the device is exclusive.
        return [Device(backend="apple", index=0, name=chip or "Apple Silicon",
                       memory_total_mib=total_mib, memory_used_mib=self.memory_used_mib(total_mib),
                       exclusive=True)]

    @staticmethod
    def memory_used_mib(total_mib: int) -> int:
        """What of ``total_mib`` is in use now (D47): the share the kernel does not count as
        available; 0 when its level cannot be read (placement then sees all of it, as before
        1.2).

        ``kern.memorystatus_level`` is the percentage of memory AVAILABLE, not a pressure score:
        XNU's memorystatus code sets it as ``memorystatus_available_pages * 100 /
        atop_64(max_mem)``, and ``memory_pressure`` prints the same number as "System-wide
        memory free percentage". Higher means more free memory.
        """
        try:
            available_percent = int(subprocess.run(
                ["sysctl", "-n", "kern.memorystatus_level"], check=True, capture_output=True,
                text=True, timeout=10).stdout)
        except Exception:  # noqa: BLE001 - an unread level is no reason to refuse the device
            return 0
        if not 0 <= available_percent <= 100:
            return 0
        return total_mib * (100 - available_percent) // 100
