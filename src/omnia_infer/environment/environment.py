"""``Environment``: ``Platform`` plus this machine's measured limits (§2.4)."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Mapping, Optional

from omnia_infer.environment.memory_model import MemoryModel
from omnia_infer.environment.platform import Platform

if TYPE_CHECKING:
    from omnia_infer.devices.machine_report import MachineReport


@dataclasses.dataclass(frozen=True)
class Environment:
    """What a build is checked against: the platform it runs on, and what this machine allows."""

    platform: Platform
    memory: MemoryModel
    #: The max CUDA runtime version the driver takes; None off NVIDIA.
    cuda_driver: Optional[str] = None
    #: Linux only; None elsewhere or when it could not be read.
    glibc: Optional[str] = None
    #: ``[devices] exclusive = false``: a shared box, where "one free device" applies.
    shared_gpus: bool = False
    #: ``[backends]``/operator binaries that waive a build's ``needs`` (e.g. ``llamacpp``:
    #: ``{"llamacpp": "/opt/llama.cpp/llama-server"}``).
    operator_binaries: Mapping[str, str] = dataclasses.field(default_factory=dict)

    @classmethod
    def from_report(cls, report: "MachineReport", *, shared_gpus: bool = False,
                    operator_binaries: Mapping[str, str] = ()) -> "Environment":
        """``report`` (what :class:`~omnia_infer.devices.MachineProbe` measured) as an
        ``Environment`` (what a build is checked against)."""
        accelerator = report.accelerators.primary()
        platform = Platform(report.os, report.arch, accelerator)
        kind = "unified" if report.os == "macos" else "discrete"
        budgets = {gpu.id: gpu.memory_total_mib for gpu in report.gpus}
        memory = MemoryModel(kind, report.ram_mib, budgets)
        return cls(platform, memory, cuda_driver=report.accelerators.cuda_max,
                   glibc=report.glibc, shared_gpus=shared_gpus,
                   operator_binaries=dict(operator_binaries))
