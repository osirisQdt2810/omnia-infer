"""A GPU reached through its Vulkan driver, the way a managed install runs AMD and Intel GPUs,
NVIDIA GPUs on Linux, and NVIDIA GPUs whose driver is too old for the CUDA build.

Found when the Vulkan loader loads and, on Linux, a hardware driver (an ICD file) is installed.
Mesa's lavapipe ICD is the CPU pretending to be a GPU, so it does not count. Vulkan says nothing
about memory without a Vulkan program to ask, so the device's memory is reported as unknown (0)
and a model meant for it declares no ``required_mib``.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

from omnia_llm.devices.base import Device, DeviceProbe
from omnia_llm.devices.registry import register_device_probe
from omnia_llm.devices.support import Host, Support

#: Where Linux keeps the installed Vulkan drivers' manifests.
ICD_DIRS = (Path("/usr/share/vulkan/icd.d"), Path("/etc/vulkan/icd.d"))
#: Software drivers: a Vulkan device that is really the CPU.
_SOFTWARE_ICDS = ("lvp_icd",)


def _loads(library: str) -> bool:
    try:
        (ctypes.WinDLL if os.name == "nt" else ctypes.CDLL)(library)  # type: ignore[attr-defined]
    except OSError:
        return False
    return True


def _hardware_icds() -> list[Path]:
    found = []
    for folder in ICD_DIRS:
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
            return Support.ready("vulkan") if _loads("vulkan-1.dll") else Support.absent()
        if host.system == "linux" and _loads("libvulkan.so.1") and _hardware_icds():
            return Support.ready("vulkan")
        return Support.absent()

    def list_devices(self) -> list[Device]:
        # One device, as llama.cpp's Vulkan build takes the first GPU by default; this user's.
        return [Device(backend="vulkan", index=0, name="Vulkan GPU", memory_total_mib=0,
                       exclusive=True)]
