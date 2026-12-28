"""The CPU and system RAM — always available, the fallback when there is no accelerator.

Its one device reports the RAM in use where the system says what is available (Linux,
Windows): placement reads it before keeping part of a model's weights in system RAM."""

from __future__ import annotations

import os
import platform
from typing import Optional

from omnia_infer.core.devices import Device, DeviceProbe, Support, register_device_probe
from omnia_infer.core.devices.machine.host import Host

_MIB = 1024 * 1024
#: Linux's own account of memory, MemAvailable included.
_MEMINFO = "/proc/meminfo"


def _total_ram_mib() -> int:
    if os.name == "nt":
        return _windows_ram_mib()
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // _MIB
    except (ValueError, OSError, AttributeError):  # pragma: no cover - platform dependent
        return 0


def _available_ram_mib() -> Optional[int]:
    """The RAM a new allocation may take without swapping; None where it cannot be read."""
    if os.name == "nt":
        return _windows_ram_mib(available=True) or None
    try:
        with open(_MEMINFO, encoding="ascii") as meminfo:
            for line in meminfo:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def _windows_ram_mib(available: bool = False) -> int:
    """The physical memory Windows reports (it has no sysconf), or what of it is available;
    0 when it cannot be read."""
    import ctypes

    class MemoryStatus(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    *((name, ctypes.c_ulonglong) for name in (
                        "ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
                        "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual"))]

    status = MemoryStatus()
    status.dwLength = ctypes.sizeof(status)
    try:
        ok = ctypes.windll.kernel32.GlobalMemoryStatusEx(  # type: ignore[attr-defined]
            ctypes.byref(status))
        if not ok:
            return 0
    except (AttributeError, OSError):  # pragma: no cover - not Windows
        return 0
    return (status.ullAvailPhys if available else status.ullTotalPhys) // _MIB


@register_device_probe("cpu")
class CpuProbe(DeviceProbe):
    priority = 90

    @classmethod
    def available(cls) -> bool:
        return True

    @classmethod
    def support(cls, host: Host) -> Support:
        return Support.ready("cpu")

    def list_devices(self) -> list[Device]:
        # Hide every GPU from the process, so a library cannot pick one up on its own.
        total = _total_ram_mib()
        available = _available_ram_mib()
        used = max(0, total - available) if available is not None and total else 0
        return [Device(backend="cpu", index=0, name=platform.processor() or "CPU",
                       memory_total_mib=total, memory_used_mib=used, exclusive=True,
                       env=(("CUDA_VISIBLE_DEVICES", ""), ("HIP_VISIBLE_DEVICES", "")))]
