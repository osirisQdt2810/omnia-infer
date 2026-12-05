"""Devices: the abstraction. Each platform's probe lives in ``omnia_infer.platforms.<platform>``."""

from omnia_infer.devices.adapters import DisplayAdapters
from omnia_infer.devices.base import Device, DeviceError, DeviceProbe
from omnia_infer.devices.cpu_load import CpuLoad
from omnia_infer.devices.host import CRuntime, Host
from omnia_infer.devices.registry import DEVICE_PROBES, detect, register_device_probe
from omnia_infer.devices.support import Reason, Support

__all__ = ["DEVICE_PROBES", "CRuntime", "CpuLoad", "Device", "DeviceError", "DeviceProbe",
           "DisplayAdapters", "Host", "Reason", "Support", "detect", "register_device_probe"]
