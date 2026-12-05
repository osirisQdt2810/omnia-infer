"""This machine as a managed install names it: its OS, its architecture, and what the pinned
builds for it need from its drivers."""

from __future__ import annotations

import dataclasses
import platform
from typing import Optional

#: The operating systems by the names the capability report uses.
_SYSTEMS = {"Darwin": "macos", "Windows": "windows", "Linux": "linux"}
#: One name per architecture, whatever the OS calls it.
_ARCHES = {"amd64": "x86_64", "x86_64": "x86_64", "x64": "x86_64", "arm64": "arm64",
           "aarch64": "arm64"}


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
