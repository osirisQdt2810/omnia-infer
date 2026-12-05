"""The CPU and system RAM — always available, the fallback when there is no accelerator."""

from __future__ import annotations

import os
import platform

from omnia_infer.devices.base import Device, DeviceProbe
from omnia_infer.devices.host import Host
from omnia_infer.devices.registry import register_device_probe
from omnia_infer.devices.support import Support

_MIB = 1024 * 1024


def _total_ram_mib() -> int:
    if os.name == "nt":
        return _windows_ram_mib()
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // _MIB
    except (ValueError, OSError, AttributeError):  # pragma: no cover - platform dependent
        return 0


def _windows_ram_mib() -> int:
    """The physical memory Windows reports (it has no sysconf); 0 when it cannot be read."""
    import ctypes

    class MemoryStatus(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    *((name, ctypes.c_ulonglong) for name in (
                        "ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
                        "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual"))]

    status = MemoryStatus()
    status.dwLength = ctypes.sizeof(status)
    try:
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # type: ignore[attr-defined]
            return 0
    except (AttributeError, OSError):  # pragma: no cover - not Windows
        return 0
    return status.ullTotalPhys // _MIB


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
        return [Device(backend="cpu", index=0, name=platform.processor() or "CPU",
                       memory_total_mib=_total_ram_mib(), exclusive=True,
                       env=(("CUDA_VISIBLE_DEVICES", ""), ("HIP_VISIBLE_DEVICES", "")))]
