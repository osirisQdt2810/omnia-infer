"""What a build is checked against: the platform it runs on, and what this machine allows (§2.4).

    PlatformPattern, Platform  the axis builds are declared against — never a measured value
    MemoryModel                unified | discrete; per-device budgets, judged against CAPACITY
    Environment                Platform plus this machine's measured limits

Unified memory (the Mac) splits one pool between every device; discrete memory (a dGPU) gives
each device its own. Whether a model can EVER run somewhere does not change by the minute the way
free memory does, so a budget is judged against capacity, never current use.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, ClassVar, Mapping, Optional

if TYPE_CHECKING:
    from omnia_infer.core.devices.machine.report import MachineReport


@dataclasses.dataclass(frozen=True)
class PlatformPattern:
    """What a build's platform row matches: ``"*"`` in any field matches everything."""

    os: str = "*"            # "macos" | "windows" | "linux" | "*"
    arch: str = "*"           # "arm64" | "x86_64" | "*"
    accelerator: str = "*"    # "metal" | "cuda" | "rocm" | "vulkan" | "cpu" | "*"

    ANY: ClassVar["PlatformPattern"]

    def matches(self, platform: "Platform") -> bool:
        return (self._field(self.os, platform.os) and self._field(self.arch, platform.arch)
                and self._field(self.accelerator, platform.accelerator))

    @staticmethod
    def _field(pattern: str, value: str) -> bool:
        return pattern == "*" or pattern == value


PlatformPattern.ANY = PlatformPattern()


@dataclasses.dataclass(frozen=True)
class Platform:
    """This machine's OS, architecture and GPU family — what decides which BUILDS exist."""

    os: str
    arch: str
    accelerator: str

    def matches(self, pattern: PlatformPattern) -> bool:
        return pattern.matches(self)

    @property
    def family(self) -> str:
        """``<os>/<accelerator>`` (``linux/cuda``): what a cluster's machines must share, as a
        launch is built for the coordinator's own."""
        return f"{self.os}/{self.accelerator}"


@dataclasses.dataclass(frozen=True)
class MemoryModel:
    #: ``unified`` (one pool, shared with the GPU) or ``discrete`` (each device its own).
    kind: str
    ram_mib: int
    #: What each device (by id) may be asked to give a single model; None where unknown (a
    #: Vulkan GPU reports no usable total).
    device_budget_mib: Mapping[str, Optional[int]] = dataclasses.field(default_factory=dict)

    @property
    def cpu_budget_mib(self) -> int:
        """Half of RAM on unified memory (the model shares it with everything else running);
        all but 1 GiB on discrete (the OS and the gateway itself)."""
        return self.ram_mib // 2 if self.kind == "unified" else max(0, self.ram_mib - 1024)

    def budget_for(self, device_id: str) -> Optional[int]:
        return self.device_budget_mib.get(device_id)


@dataclasses.dataclass(frozen=True)
class Environment:
    """What a build is checked against: the platform it runs on, and what this machine allows."""

    platform: Platform
    memory: MemoryModel
    #: The max CUDA runtime version the driver takes; None off NVIDIA.
    cuda_driver: Optional[str] = None
    #: Linux only; None elsewhere or when it could not be read.
    glibc: Optional[str] = None
    #: The Container's ``shared_gpus``: a shared box, where "one free device" applies (not
    #: ``[devices] exclusive``, which is about whose processes a GPU holds).
    shared_gpus: bool = False
    #: ``[backends]``/operator binaries that waive a build's ``needs`` (e.g. ``llamacpp``:
    #: ``{"llamacpp": "/opt/llama.cpp/llama-server"}``).
    operator_binaries: Mapping[str, str] = dataclasses.field(default_factory=dict)
    #: Each GPU's name as its probe reports it (``"nvidia:0"`` -> ``"NVIDIA GeForce RTX
    #: 3060"``, ``"apple:0"`` -> ``"Apple M4"``): what a speed estimate looks up (1.1, D40).
    device_names: Mapping[str, str] = dataclasses.field(default_factory=dict)
    #: The processor's name as the OS gives it ("" when unknown; ``arm`` on a Mac, whose chip
    #: name is its GPU's).
    cpu_name: str = ""
    #: macOS only (``"15.6"``); None elsewhere or when it could not be read.
    macos: Optional[str] = None

    @classmethod
    def from_report(cls, report: "MachineReport", *, shared_gpus: bool = False,
                    operator_binaries: Mapping[str, str] = ()) -> "Environment":
        """``report`` (what :class:`~omnia_infer.core.devices.MachineProbe` measured) as an
        ``Environment`` (what a build is checked against)."""
        accelerator = report.accelerators.primary()
        platform = Platform(report.os, report.arch, accelerator)
        kind = "unified" if report.os == "macos" else "discrete"
        budgets = {gpu.id: gpu.memory_total_mib for gpu in report.gpus}
        memory = MemoryModel(kind, report.ram_mib, budgets)
        return cls(platform, memory, cuda_driver=report.accelerators.cuda_max,
                   glibc=report.glibc, macos=report.macos, shared_gpus=shared_gpus,
                   operator_binaries=dict(operator_binaries),
                   device_names={gpu.id: gpu.name for gpu in report.gpus},
                   cpu_name=report.cpu.model)
