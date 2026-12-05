"""The memory a mode has to spare: half the RAM on the CPU and on Apple's unified memory, and a
discrete GPU's memory less a reserve."""

from __future__ import annotations

from typing import Optional, Sequence

from omnia_infer.devices import DeviceError, DeviceProbe, Support

#: What a discrete GPU keeps for itself and the desktop beyond a model's own needs.
_GPU_RESERVE_MIB = 1024


class HostMemory:
    """This host's RAM and largest device memory, read through its probes, and the budgets."""

    def __init__(self, probes: Sequence[type[DeviceProbe]]) -> None:
        self.probes = list(probes)

    def ram_mib(self) -> int:
        cpu = next((p for p in self.probes if p.registry_name == "cpu"), None)
        return self._largest(cpu) if cpu is not None else 0

    def vram_mib(self, answers: list[tuple[type[DeviceProbe], Support]]) -> int:
        """The largest device memory a probe that found its hardware, and runs here, can read;
        0 if none can (a Vulkan GPU says nothing about its memory).

        Found is not enough: an Intel Mac is found, to say why it has no GPU build, and the
        Apple probe would read its whole RAM as a GPU's.
        """
        return max((self._largest(probe) for probe, answer in answers
                    if answer.found and probe.available()), default=0)

    @staticmethod
    def shared_budget(ram: int) -> Optional[int]:
        """What a model may take of memory the system shares: half; None when unknown."""
        return ram // 2 if ram else None

    @staticmethod
    def gpu_budget(vram: int) -> Optional[int]:
        """What a model may take of a discrete GPU: all but a reserve; None when unknown."""
        return max(vram - _GPU_RESERVE_MIB, 0) or None

    @staticmethod
    def _largest(probe: type[DeviceProbe]) -> int:
        try:
            return max((d.memory_total_mib for d in probe().list_devices()), default=0)
        except (DeviceError, OSError, ValueError):  # ValueError: a tool's output it cannot parse
            return 0
