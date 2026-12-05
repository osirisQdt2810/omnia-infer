"""Devices: where a model can run. Each platform's probe lives in
``omnia_infer.platforms.<platform>``.

    device.py    Device: one device, and what counts as free on a shared machine
    probe.py     DeviceProbe: lists one kind of hardware's devices, and picks one
    support.py   Support, Reason: whether a managed build can run on that hardware, or why not
    registry.py  DEVICE_PROBES, ``@register_device_probe``, and ``detect()`` for ``auto``
    machine/     this machine itself: its OS and C runtime, display adapters, CPU load
"""

from omnia_infer.devices.device import Device, DeviceError
from omnia_infer.devices.machine import CpuLoad, CRuntime, DisplayAdapters, Host
from omnia_infer.devices.probe import DeviceProbe
from omnia_infer.devices.registry import DEVICE_PROBES, detect, register_device_probe
from omnia_infer.devices.support import Reason, Support

__all__ = ["DEVICE_PROBES", "CRuntime", "CpuLoad", "Device", "DeviceError", "DeviceProbe",
           "DisplayAdapters", "Host", "Reason", "Support", "detect", "register_device_probe"]
