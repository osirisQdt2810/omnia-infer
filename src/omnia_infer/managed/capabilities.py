"""What this machine can run as a managed install: ``GET /capabilities`` and
``omnia-infer capabilities --json`` both answer :meth:`Capabilities.report`.

* CPU mode runs wherever a CPU build is pinned for the OS and architecture.
* GPU mode asks every probe, in priority order, whether its hardware can run a pinned build. The
  first that can is the backend. When none can, the answer is the most useful refusal: hardware
  that was found with no pinned build, then hardware found but unusable (an old driver, a missing
  Vulkan driver, an Intel Mac), then "no GPU".
* Each mode lists the pinned models, in its order of preference, with the recommended one: by RAM
  for the CPU, by the GPU's memory for the GPU.
"""

from __future__ import annotations

from typing import Optional, Sequence

from omnia_infer import __version__
from omnia_infer.devices import DEVICE_PROBES, DeviceError, DeviceProbe, Host, Reason, Support
from omnia_infer.managed.home import ManagedHome
from omnia_infer.managed.pins import LlamaCppBuilds, ModelCatalog

#: What a discrete GPU keeps for itself and the desktop beyond a model's own needs.
_GPU_RESERVE_MIB = 1024


class Capabilities:
    """The capability report for one host, from its probes and the pinned builds and models."""

    def __init__(self, probes: Sequence[type[DeviceProbe]], catalog: ModelCatalog,
                 builds: LlamaCppBuilds, *, host: Optional[Host] = None,
                 home: Optional[ManagedHome] = None) -> None:
        self.probes = sorted(probes, key=lambda p: p.priority)
        self.catalog = catalog
        self.builds = builds
        self.host = host or builds.host()
        self.home = home

    @classmethod
    def here(cls, home: Optional[ManagedHome] = None) -> Capabilities:
        """Every registered probe, the pinned builds and models, this machine."""
        import omnia_infer.platforms  # noqa: F401 - registers every probe

        return cls([probe for _, probe in DEVICE_PROBES.items()], ModelCatalog(),
                   LlamaCppBuilds(), home=home)

    def support(self, mode: str) -> Support:
        """Whether ``mode`` (``cpu`` or ``gpu``) can run here, on which backend, or why not."""
        if mode == "cpu":
            return self._cpu()
        if mode == "gpu":
            return self._gpu(self._answers())
        raise ValueError(f"no mode {mode!r}; the modes are cpu and gpu")

    def report(self, *, current_mode: str) -> dict:
        """The capability report (see the module docstring); ``current_mode`` is the mode being
        served, or "" when none is."""
        answers = self._answers()
        gpu = self._gpu(answers)
        ram = self._ram_mib()
        vram = ram if gpu.backend == "metal" else self._vram_mib(answers)
        budgets = {"cpu": self._shared_budget(ram),
                   "gpu": self._shared_budget(ram) if gpu.backend == "metal"
                   else self._gpu_budget(vram)}
        modes = {"cpu": self._cpu(), "gpu": gpu}
        return {
            "version": __version__,
            "managed": bool(self.home and self.home.managed),
            "os": self.host.system,
            "arch": self.host.arch,
            "current_mode": current_mode,
            "modes": {mode: {**support.to_dict(), "engine_ready": self._engine_ready(support)}
                      for mode, support in modes.items()},
            "detected": [probe.registry_name for probe, answer in answers if answer.found],
            "memory": {"ram_mib": ram, "vram_mib": vram},
            "recommended_models": {
                mode: self.catalog.listing(mode, budgets[mode]) if modes[mode].supported else []
                for mode in modes},
            "models_present": [m.id for m in self.catalog.models()
                               if self.home and self.home.has_model(m)],
        }

    # --- the modes -----------------------------------------------------------------------------
    def _answers(self) -> list[tuple[type[DeviceProbe], Support]]:
        return [(probe, self._buildable(probe.support(self.host)))
                for probe in self.probes if probe.registry_name != "cpu"]

    def _cpu(self) -> Support:
        if self.builds.find(self.host, "cpu") is None:
            return Support.refused(Reason.NO_BUILD, "No llama.cpp build is pinned for "
                                   f"{self.host.system} on {self.host.arch}.")
        return Support.ready("cpu")

    def _buildable(self, answer: Support) -> Support:
        """``answer``, refused when nothing is pinned for the backend it found."""
        if answer.supported and self.builds.find(self.host, answer.backend) is None:
            return Support.refused(Reason.NO_BUILD, f"No llama.cpp {answer.backend} build is "
                                   f"pinned for {self.host.system} on {self.host.arch}.")
        return answer

    @staticmethod
    def _gpu(answers: list[tuple[type[DeviceProbe], Support]]) -> Support:
        for _probe, answer in answers:
            if answer.supported:
                return answer
        found = [answer for _probe, answer in answers if answer.found]
        no_build = [answer for answer in found if answer.reason_code == Reason.NO_BUILD]
        return (no_build or found or [Support.absent()])[0]

    def _engine_ready(self, support: Support) -> bool:
        build = self.builds.find(self.host, support.backend) if support.supported else None
        return bool(build and self.home and self.home.has_build(build))

    # --- memory --------------------------------------------------------------------------------
    @staticmethod
    def _shared_budget(ram: int) -> Optional[int]:
        """What a model may take of memory the system shares: half; None when unknown."""
        return ram // 2 if ram else None

    @staticmethod
    def _gpu_budget(vram: int) -> Optional[int]:
        """What a model may take of a discrete GPU: all but a reserve; None when unknown."""
        return max(vram - _GPU_RESERVE_MIB, 0) or None

    def _ram_mib(self) -> int:
        cpu = next((p for p in self.probes if p.registry_name == "cpu"), None)
        return self._largest(cpu) if cpu is not None else 0

    def _vram_mib(self, answers: list[tuple[type[DeviceProbe], Support]]) -> int:
        """The largest device memory a probe that found its hardware, and runs here, can read;
        0 if none can (a Vulkan GPU says nothing about its memory).

        Found is not enough: an Intel Mac is found, to say why it has no GPU build, and the
        Apple probe would read its whole RAM as a GPU's.
        """
        return max((self._largest(probe) for probe, answer in answers
                    if answer.found and probe.available()), default=0)

    @staticmethod
    def _largest(probe: type[DeviceProbe]) -> int:
        try:
            return max((d.memory_total_mib for d in probe().list_devices()), default=0)
        except (DeviceError, OSError, ValueError):  # ValueError: a tool's output it cannot parse
            return 0
