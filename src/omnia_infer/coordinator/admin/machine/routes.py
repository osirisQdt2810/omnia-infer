"""``MachineRouter``: ``GET /admin/machine``."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from fastapi import APIRouter

from omnia_infer.client.schemas.admin.machine import (
    Accelerators,
    CpuInfo,
    GpuInfo,
    MachineReport,
    ModeSupportInfo,
)

if TYPE_CHECKING:
    from omnia_infer.coordinator.admin.machine.service import MachineService


class MachineRouter:
    def __init__(self, machine: "MachineService") -> None:
        self.machine = machine

    def router(self) -> APIRouter:
        router = APIRouter()
        router.add_api_route("/admin/machine", self.report, methods=["GET"],
                             response_model=MachineReport)
        return router

    async def report(self) -> MachineReport:
        """Probing runs real tools (nvidia-smi and the like), so it is done off the loop."""
        domain = await asyncio.to_thread(self.machine.report)
        return MachineReport(
            os=domain.os, arch=domain.arch, python=domain.python,
            cpu=CpuInfo(domain.cpu.cores, domain.cpu.model, domain.cpu.load_1m),
            ram_mib=domain.ram_mib, glibc=domain.glibc,
            gpus=tuple(GpuInfo(g.backend, g.index, g.name, g.memory_total_mib,
                               g.memory_used_mib, g.eligible, g.eligibility)
                       for g in domain.gpus),
            accelerators=Accelerators(cuda_driver=domain.accelerators.cuda_max,
                                     cuda_max=domain.accelerators.cuda_max,
                                     metal=domain.accelerators.metal,
                                     rocm=domain.accelerators.rocm,
                                     vulkan=domain.accelerators.vulkan),
            mode_support={mode.value: ModeSupportInfo(supported=supported)
                         for mode, supported in domain.mode_support().items()})
