"""Where a model can run — this machine, its devices, and what it allows.

    ownership.py      ProcessOwners: whether a GPU's process is this server's own user's;
                      HiddenApps: its own models among those it cannot see
    machine_probe.py  MachineProbe: every registered probe -> one MachineReport
    machine/          this machine itself: host, adapters, CPU load, report, environment, checks,
                      hardware (its devices' vendor speeds)
    probes/           How each family of hardware is found, one folder each.
    base.py           What a device is, when it counts as free, and how one is picked.
    compatibility/    Whether something can run on this machine, and if not, why.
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
