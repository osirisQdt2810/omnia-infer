"""Layer 1: where a model can run — this machine, its devices, and what it allows.

    probe.py          Device, DeviceError, DeviceProbe, Eligibility, EligibilityCode,
                      DevicesInUse; DEVICE_PROBES, register_device_probe, ``detect()`` for
                      ``auto``
    ownership.py      ProcessOwners: whether a GPU's process is this server's own user's
    support.py        Support, Reason: whether a managed build can run on that hardware
    machine_probe.py  MachineProbe: every registered probe -> one MachineReport
    machine/          this machine itself: host, adapters, CPU load, report, environment, checks,
                      hardware (its devices' vendor speeds)
    probes/           one probe per platform; imported by ``detect()`` and the Container only

Imports only ``core``.
"""

from omnia_infer.devices.machine_probe import MachineProbe
from omnia_infer.devices.ownership import ProcessOwners
from omnia_infer.devices.probe import (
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
from omnia_infer.devices.support import Reason, Support

__all__ = ["DEVICE_PROBES", "Device", "DeviceError", "DeviceProbe", "DevicesInUse",
           "Eligibility", "EligibilityCode", "MachineProbe", "ProcessOwners", "Reason", "Support",
           "detect", "register_device_probe"]
