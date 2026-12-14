"""``MachineReport``: the one description of this machine (§2.4).

Holds: ``CpuInfo``, ``GpuInfo``, ``Accelerators``, ``MachineReport``.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Mapping, Optional

if TYPE_CHECKING:
    from omnia_infer.client.schemas.values import Mode


@dataclasses.dataclass(frozen=True)
class CpuInfo:
    cores: int
    model: str = ""
    load_1m: Optional[float] = None


@dataclasses.dataclass(frozen=True)
class GpuInfo:
    backend: str
    index: int
    name: str
    memory_total_mib: int
    memory_used_mib: int = 0
    #: Whether ``[devices] exclusive`` lets a new model start here.
    eligible: bool = True
    #: Why, naming no other user ("in use by another user", "no processes", ...).
    eligibility: str = ""

    @property
    def id(self) -> str:
        return f"{self.backend}:{self.index}"


@dataclasses.dataclass(frozen=True)
class Accelerators:
    #: An NVIDIA GPU was found here (an ``EnvCheck`` may still refuse a build on its driver).
    cuda: bool = False
    #: The max CUDA runtime the driver takes ("12.4"); None when NVIDIA is present but the
    #: driver's own version could not be read (§7: needs a real GPU to verify).
    cuda_max: Optional[str] = None
    metal: bool = False
    rocm: bool = False
    vulkan: bool = False

    def primary(self) -> str:
        """The GPU family this machine's builds are judged against (§2.4's ``Platform.
        accelerator``): the first a model could actually compute on, else ``"cpu"``."""
        if self.cuda:
            return "cuda"
        if self.metal:
            return "metal"
        if self.rocm:
            return "rocm"
        if self.vulkan:
            return "vulkan"
        return "cpu"


@dataclasses.dataclass(frozen=True)
class MachineReport:
    os: str
    arch: str
    python: str
    cpu: CpuInfo
    ram_mib: int
    glibc: Optional[str] = None
    gpus: tuple[GpuInfo, ...] = ()
    accelerators: Accelerators = dataclasses.field(default_factory=Accelerators)
    #: macOS's version (``"15.6"``); None elsewhere or when it could not be read.
    macos: Optional[str] = None

    def mode_support(self) -> Mapping["Mode", bool]:
        """Whether each mode is "usable for something" here — a machine-level fact; whether a
        particular ENGINE can use it is that engine's own ``support()`` (§2.4)."""
        from omnia_infer.client.schemas.values import Mode

        return {Mode.CPU: True, Mode.GPU: self.accelerators.primary() != "cpu"}
