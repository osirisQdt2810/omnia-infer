"""This machine itself, as a probe or a managed install needs to know it.

    host.py      Host: its OS and architecture, and (CRuntime) the C/C++ runtime it loads
    adapters.py  DisplayAdapters: the display adapters Windows reports
    cpu_load.py  CpuLoad: how busy its CPU is as a model starts
"""

from omnia_infer.devices.machine.adapters import DisplayAdapters
from omnia_infer.devices.machine.cpu_load import CpuLoad
from omnia_infer.devices.machine.host import CRuntime, Host

__all__ = ["CRuntime", "CpuLoad", "DisplayAdapters", "Host"]
