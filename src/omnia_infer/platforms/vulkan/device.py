"""A GPU reached through its Vulkan driver, the way a managed install runs AMD and Intel GPUs,
NVIDIA GPUs on Linux, and NVIDIA GPUs whose driver is too old for the CUDA build.

Found when the Vulkan loader loads and, on Linux, a hardware driver (an ICD file) is installed.
Mesa's lavapipe ICD is the CPU pretending to be a GPU, so it does not count. Vulkan says nothing
about memory without a Vulkan program to ask, so the device's memory is reported as unknown (0),
and a model's ``required_mib`` never keeps it from starting there
(:meth:`~omnia_infer.devices.base.Device.has_room`).
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

from omnia_infer.devices.adapters import DisplayAdapters
from omnia_infer.devices.base import Device, DeviceProbe
from omnia_infer.devices.host import Host
from omnia_infer.devices.registry import register_device_probe
from omnia_infer.devices.support import Reason, Support

#: Where Linux keeps the installed Vulkan drivers' manifests (with ``$XDG_DATA_HOME``'s, below).
ICD_DIRS = (Path("/usr/share/vulkan/icd.d"), Path("/usr/local/share/vulkan/icd.d"),
            Path("/etc/vulkan/icd.d"))
#: Software drivers: a Vulkan device that is really the CPU (Mesa's lavapipe, SwiftShader).
_SOFTWARE_ICDS = ("lvp_icd", "swiftshader_icd")


def _loads(library: str) -> bool:
    try:
        (ctypes.WinDLL if os.name == "nt" else ctypes.CDLL)(library)  # type: ignore[attr-defined]
    except OSError:
        return False
    return True


def _hardware_icds() -> list[Path]:
    data_home = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    found = []
    for folder in (*ICD_DIRS, data_home / "vulkan" / "icd.d"):
        if folder.is_dir():
            found += [p for p in folder.glob("*.json") if not p.name.startswith(_SOFTWARE_ICDS)]
    return found


@register_device_probe("vulkan")
class VulkanProbe(DeviceProbe):
    #: After the CPU, which is always available: ``auto`` never picks this. A config names it.
    priority = 95

    @classmethod
    def available(cls) -> bool:
        return cls.support(Host.current()).supported

    @classmethod
    def support(cls, host: Host) -> Support:
        if host.system == "windows":
            if _loads("vulkan-1.dll"):
                return Support.ready("vulkan")
            if DisplayAdapters.any("amd", "radeon", "intel"):
                # Their drivers bring Vulkan: without it, the GPU is there and its driver is not.
                return Support.refused(Reason.DRIVER_MISSING, "An AMD or Intel GPU was found but "
                                       "not its driver: install or update it from AMD or Intel.")
            return Support.absent()
        if host.system == "linux" and _loads("libvulkan.so.1") and _hardware_icds():
            return Support.ready("vulkan")
        return Support.absent()

    def list_devices(self) -> list[Device]:
        # One device, as llama.cpp's Vulkan build takes the first GPU by default; this user's.
        return [Device(backend="vulkan", index=0, name="Vulkan GPU", memory_total_mib=0,
                       exclusive=True)]
