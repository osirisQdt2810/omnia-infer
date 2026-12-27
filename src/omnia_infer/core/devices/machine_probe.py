"""``MachineProbe``: every registered :class:`~omnia_infer.core.devices.probe.DeviceProbe` ->
one :class:`~omnia_infer.core.devices.machine.report.MachineReport`.

Runs real tools (``nvidia-smi`` and the like), so it is called off the event loop (§2.4). Each
GPU says whether ``[devices] exclusive`` lets a new model start on it, and why.
"""

from __future__ import annotations

import os
import platform
from typing import Optional, Sequence

from omnia_infer.core.devices.machine.cpu_load import CpuLoad
from omnia_infer.core.devices.machine.host import CRuntime, Host
from omnia_infer.core.devices.machine.report import Accelerators, CpuInfo, GpuInfo, MachineReport
from omnia_infer.core.devices.probe import DEVICE_PROBES, DeviceError


def _ram_mib() -> int:
    """Total physical RAM, best effort: POSIX's own sysconf, or Windows' own API."""
    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024 * 1024))
    except (AttributeError, ValueError, OSError):
        pass
    try:
        import ctypes

        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                       ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                       ("ullTotalPageFile", ctypes.c_ulonglong),
                       ("ullAvailPageFile", ctypes.c_ulonglong),
                       ("ullTotalVirtual", ctypes.c_ulonglong),
                       ("ullAvailVirtual", ctypes.c_ulonglong),
                       ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(  # type: ignore[attr-defined]
            ctypes.byref(status))
        return int(status.ullTotalPhys / (1024 * 1024))
    except Exception:  # noqa: BLE001 - unknown is better than a crashed report
        return 0


class MachineProbe:
    def __init__(self, probes: Optional[Sequence[type]] = None,
                host: Optional[Host] = None, *, user_exclusive: bool = True) -> None:
        self._probes = probes if probes is not None else [cls for _name, cls in
                                                           DEVICE_PROBES.items()
                                                           if cls.available()]
        self._host = host or Host.current()
        self.user_exclusive = user_exclusive

    def report(self) -> MachineReport:
        gpus: list[GpuInfo] = []
        cuda = metal = rocm = vulkan = False
        for probe_cls in self._probes:
            name = getattr(probe_cls, "registry_name", "")
            if name in ("cpu", ""):
                continue
            probe = probe_cls()
            probe.user_exclusive = self.user_exclusive
            try:
                devices = probe.list_devices()
            except DeviceError:
                continue
            for d in devices:
                eligibility = probe.eligibility(d)
                gpus.append(GpuInfo(d.backend, d.index, d.name, d.memory_total_mib,
                                    d.memory_used_mib, eligible=eligibility.eligible,
                                    eligibility=eligibility.reason))
            if name == "nvidia":
                cuda = True
            elif name == "apple":
                metal = True
            elif name == "rocm":
                rocm = True
            elif name == "vulkan":
                vulkan = True
        runtime = CRuntime.current()
        load = CpuLoad.read(0.7)
        cpu = CpuInfo(cores=os.cpu_count() or 1, model=platform.processor() or platform.machine(),
                     load_1m=load.load if load is not None else None)
        return MachineReport(
            os=self._host.system, arch=self._host.arch, python=platform.python_version(),
            cpu=cpu, ram_mib=_ram_mib(),
            glibc=".".join(map(str, runtime.glibc)) if runtime.glibc else None, gpus=tuple(gpus),
            macos=(platform.mac_ver()[0] or None) if self._host.system == "macos" else None,
            # cuda_max (the driver's own max runtime version, nvidia-smi's "CUDA Version"
            # column) needs a real NVIDIA driver to read; left unset here (§7: verify on a
            # real GPU). `cuda` alone is enough for Platform.accelerator / EnvCheck.
            accelerators=Accelerators(cuda=cuda, cuda_max=None, metal=metal, rocm=rocm,
                                      vulkan=vulkan))
