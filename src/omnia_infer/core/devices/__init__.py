"""Layer 1: where a model can run — this machine, its devices, and what it allows.

    probe.py          Device, DeviceError, DeviceProbe, Eligibility, EligibilityCode, DevicesInUse;
                      DEVICE_PROBES, register_device_probe, ``detect()`` for ``auto``
    ownership.py      ProcessOwners: whether a GPU's process is this server's own user's;
                      HiddenApps: its own models among those it cannot see
    support.py        Support, Reason: whether a managed build can run on that hardware
    machine_probe.py  MachineProbe: every registered probe -> one MachineReport
    machine/          this machine itself: host, adapters, CPU load, report, environment, checks,
                      hardware (its devices' vendor speeds)
    probes/           How each family of hardware is found, one folder each.

Imports only ``core``.
"""

from omnia_infer.core.devices.base import (
    DEVICE_PROBES,
    Device,
    DeviceError,
    DeviceProbe,
    DevicesInUse,
    Eligibility,
    EligibilityCode,
    detect,
    register_device_probe,
)
from omnia_infer.core.devices.compatibility.support import Reason, Support
from omnia_infer.core.devices.machine_probe import MachineProbe
from omnia_infer.core.devices.ownership import HiddenApps, ProcessOwners

__all__ = ["DEVICE_PROBES", "Device", "DeviceError", "DeviceProbe", "DevicesInUse",
           "Eligibility", "EligibilityCode", "HiddenApps", "MachineProbe", "ProcessOwners",
           "Reason", "Support", "detect", "register_device_probe"]
