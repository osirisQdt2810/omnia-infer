"""This machine itself, as a probe or a managed install needs to know it. Imports nothing
outside ``core`` and ``devices.machine``.

    host.py         Host, CRuntime: its OS and architecture, and the C/C++ runtime it loads
    adapters.py     DisplayAdapters: the display adapters Windows reports
    cpu_load.py     CpuLoad: how busy its CPU is as a model starts
    report.py       MachineReport, CpuInfo, GpuInfo, Accelerators: the one description of it
    environment.py  Environment, Platform, PlatformPattern, MemoryModel: what a build is
                    checked against
    checks.py       EnvCheck + GlibcAtLeast, CudaDriverAtLeast, MacOsAtLeast, PythonInRange
    hardware.py     DeviceSpeed, HardwareTable: a device's vendor bandwidth and FP16 figures,
                    by name (1.1, D40)
"""

from omnia_infer.core.devices.compatibility.checks import (
    CudaDriverAtLeast,
    EnvCheck,
    GlibcAtLeast,
    MacOsAtLeast,
    PythonInRange,
)
from omnia_infer.core.devices.compatibility.environment import (
    Environment,
    MemoryModel,
    Platform,
    PlatformPattern,
)
from omnia_infer.core.devices.machine.adapters import DisplayAdapters
from omnia_infer.core.devices.machine.cpu_load import CpuLoad
from omnia_infer.core.devices.machine.host import CRuntime, Host
from omnia_infer.core.devices.machine.report import Accelerators, CpuInfo, GpuInfo, MachineReport
from omnia_infer.library.catalog.offer.speed.hardware import DeviceSpeed, HardwareTable

__all__ = ["Accelerators", "CRuntime", "CpuInfo", "CpuLoad", "CudaDriverAtLeast",
           "DeviceSpeed", "DisplayAdapters", "EnvCheck", "Environment", "GlibcAtLeast",
           "GpuInfo", "HardwareTable", "Host", "MacOsAtLeast", "MachineReport", "MemoryModel",
           "Platform", "PlatformPattern", "PythonInRange"]
