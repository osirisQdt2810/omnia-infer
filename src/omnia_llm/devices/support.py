"""Whether a probe's hardware can run a managed llama.cpp build here, and if not, why.

Every probe answers :meth:`~omnia_llm.devices.base.DeviceProbe.support` for a :class:`Host`. A
refusal carries a stable ``reason_code`` a client can translate, and an English ``reason`` it can
show when it does not know the code.
"""

from __future__ import annotations

import dataclasses
import platform
from typing import Optional

#: The operating systems by the names the capability report uses.
_SYSTEMS = {"Darwin": "macos", "Windows": "windows", "Linux": "linux"}
#: One name per architecture, whatever the OS calls it.
_ARCHES = {"amd64": "x86_64", "x86_64": "x86_64", "x64": "x86_64", "arm64": "arm64",
           "aarch64": "arm64"}


class Reason:
    """The reason codes: stable, so a client may translate them."""

    NO_GPU = "no_gpu"
    DRIVER_MISSING = "driver_missing"
    DRIVER_TOO_OLD = "driver_too_old"
    UNSUPPORTED_OS = "unsupported_os"
    UNSUPPORTED_HARDWARE = "unsupported_hardware"
    VULKAN_MISSING = "vulkan_missing"
    #: Nothing is pinned for this OS, architecture and backend.
    NO_BUILD = "no_build"


@dataclasses.dataclass(frozen=True)
class Host:
    """This machine as a managed install sees it, and what its pinned builds need."""

    #: ``windows``, ``macos`` or ``linux`` (another system: its own name, lower case).
    system: str
    #: ``x86_64`` or ``arm64`` (another architecture: its own name, lower case).
    arch: str
    #: The CUDA version the pinned CUDA build for this host needs; None where none is pinned.
    cuda_needed: Optional[tuple[int, int]] = None

    @classmethod
    def current(cls, cuda_needed: Optional[tuple[int, int]] = None) -> Host:
        system = platform.system()
        machine = platform.machine().lower()
        return cls(system=_SYSTEMS.get(system, system.lower()),
                   arch=_ARCHES.get(machine, machine), cuda_needed=cuda_needed)


@dataclasses.dataclass(frozen=True)
class Support:
    """One probe's answer: its hardware is here (``found``) and usable (``supported``), or not."""

    #: The hardware this probe looks for is on this machine, usable or not.
    found: bool
    supported: bool
    #: The llama.cpp build it runs on: ``cpu``, ``metal``, ``cuda`` or ``vulkan``.
    backend: str = ""
    reason_code: str = ""
    reason: str = ""

    @classmethod
    def ready(cls, backend: str) -> Support:
        return cls(found=True, supported=True, backend=backend)

    @classmethod
    def refused(cls, code: str, reason: str, *, found: bool = True) -> Support:
        return cls(found=found, supported=False, reason_code=code, reason=reason)

    @classmethod
    def absent(cls) -> Support:
        """Nothing of this probe's on this machine."""
        return cls.refused(Reason.NO_GPU, "No GPU was found; CPU mode only.", found=False)

    def to_dict(self) -> dict:
        return {"supported": self.supported, "backend": self.backend,
                "reason_code": self.reason_code, "reason": self.reason}
