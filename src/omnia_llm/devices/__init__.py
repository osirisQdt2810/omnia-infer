"""Devices: the abstraction. Each platform's probe lives in ``omnia_llm.platforms.<platform>``."""

from omnia_llm.devices.adapters import DisplayAdapters
from omnia_llm.devices.base import Device, DeviceError, DeviceProbe
from omnia_llm.devices.cpu_load import CpuLoad
from omnia_llm.devices.host import Host
from omnia_llm.devices.registry import DEVICE_PROBES, detect, register_device_probe
from omnia_llm.devices.support import Reason, Support

__all__ = ["DEVICE_PROBES", "CpuLoad", "Device", "DeviceError", "DeviceProbe", "DisplayAdapters",
           "Host", "Reason", "Support", "detect", "register_device_probe"]
