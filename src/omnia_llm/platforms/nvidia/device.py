"""NVIDIA GPUs, read with ``nvidia-smi``; a process is pinned with CUDA_VISIBLE_DEVICES."""

from __future__ import annotations

import functools
import os
import re
import shutil
import subprocess
from typing import Optional

from omnia_llm.devices.base import Device, DeviceError, DeviceProbe
from omnia_llm.devices.host import Host
from omnia_llm.devices.registry import register_device_probe
from omnia_llm.devices.support import Reason, Support

#: nvidia-smi's banner names the newest CUDA the installed driver runs.
_CUDA_VERSION = re.compile(r"CUDA Version:\s*(\d+)\.(\d+)")


def _run(args: list[str]) -> str:
    return subprocess.run(args, check=True, capture_output=True, text=True, timeout=30).stdout


def _driver_cuda() -> Optional[tuple[int, int]]:
    """The newest CUDA the installed driver runs: nvidia-smi's banner, else ``nvcuda.dll``'s
    ``cuDriverGetVersion`` on Windows. None when there is no driver to ask."""
    if shutil.which("nvidia-smi"):
        try:
            found = _CUDA_VERSION.search(_run(["nvidia-smi"]))
        except Exception:  # noqa: BLE001 - asked again below, or no driver
            found = None
        if found:
            return int(found.group(1)), int(found.group(2))
    if os.name == "nt":
        return _nvcuda_version()
    return None


def _nvcuda_version() -> Optional[tuple[int, int]]:
    import ctypes

    try:
        library = ctypes.WinDLL("nvcuda.dll")  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        return None
    version = ctypes.c_int()
    if library.cuDriverGetVersion(ctypes.byref(version)) != 0:
        return None
    return version.value // 1000, version.value % 1000 // 10


@functools.lru_cache(maxsize=1)
def _windows_gpu_names() -> tuple[str, ...]:
    """The display adapters Windows knows of, with or without their driver. Asked once per
    process: it runs PowerShell, and the adapters do not change under a running gateway."""
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command",
             "(Get-CimInstance Win32_VideoController).Name"],
            capture_output=True, text=True, timeout=30,
            # A gateway started without a console (by Omnia) would flash one open.
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
    except (OSError, subprocess.SubprocessError):
        return ()
    return tuple(line.strip() for line in out.splitlines() if line.strip())


def _dotted(version: tuple[int, int]) -> str:
    return f"{version[0]}.{version[1]}"


@register_device_probe("nvidia")
class NvidiaProbe(DeviceProbe):
    priority = 10

    @classmethod
    def available(cls) -> bool:
        return shutil.which("nvidia-smi") is not None

    @classmethod
    def support(cls, host: Host) -> Support:
        """CUDA on Windows, when the driver runs the pinned build's CUDA. On Linux an NVIDIA
        card runs through the Vulkan build, so only why it cannot is answered here."""
        if host.system == "windows":
            return cls._windows_support(host)
        if host.system == "linux" and cls.available():
            return Support.refused(
                Reason.VULKAN_MISSING, "NVIDIA GPUs on Linux run through llama.cpp's Vulkan "
                "build, and no Vulkan driver was found: install the Vulkan loader (libvulkan1) "
                "and NVIDIA's driver with its Vulkan support.")
        return Support.absent()

    @classmethod
    def _windows_support(cls, host: Host) -> Support:
        driver = _driver_cuda()
        if driver is None:
            if any("nvidia" in name.lower() for name in _windows_gpu_names()):
                return Support.refused(Reason.DRIVER_MISSING, "An NVIDIA GPU was found but not "
                                       "its driver: install NVIDIA's driver to use it.")
            return Support.absent()
        if host.cuda_needed is None:
            return Support.refused(Reason.NO_BUILD, "No CUDA build of llama.cpp is pinned for "
                                   f"Windows on {host.arch}.")
        if driver < host.cuda_needed:
            return Support.refused(
                Reason.DRIVER_TOO_OLD, f"NVIDIA driver supports CUDA {_dotted(driver)}; "
                f"{_dotted(host.cuda_needed)} or newer is needed: update the driver.")
        return Support.ready("cuda")

    def list_devices(self) -> list[Device]:
        try:
            rows = _run([
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.used,utilization.gpu,uuid",
                "--format=csv,noheader,nounits",
            ])
            apps = _run([
                "nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader",
            ])
        except Exception as exc:  # noqa: BLE001 - one clear failure for the caller
            raise DeviceError(f"could not read nvidia-smi: {exc}") from exc
        return self.parse(rows, apps)

    @staticmethod
    def parse(rows: str, apps: str) -> list[Device]:
        busy = {line.split(",")[0].strip() for line in apps.splitlines() if line.strip()}
        devices = []
        for line in rows.splitlines():
            if not line.strip():
                continue
            index, name, total, used, util, uuid = (p.strip() for p in line.split(","))
            devices.append(Device(
                backend="nvidia",
                index=int(index),
                name=name,
                memory_total_mib=int(total),
                memory_used_mib=int(used),
                utilization_pct=int(util),
                has_compute_apps=uuid in busy,
                # The WHOLE process, including anything a library does at import time, then
                # cannot see the other cards — a flag would leave room for a stray allocation.
                # In nvidia-smi's order: CUDA's own is fastest first, and in it "7" can be
                # another card than the one found free.
                env=(("CUDA_DEVICE_ORDER", "PCI_BUS_ID"), ("CUDA_VISIBLE_DEVICES", index)),
            ))
        return devices
