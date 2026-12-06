"""What this machine can run as a managed install: ``GET /capabilities`` and
``omnia-infer capabilities --json`` both answer :meth:`Capabilities.report`.

* Whether each mode runs here, on which backend and llama-server, is
  :class:`~omnia_infer.managed.modes.ModeSupport`'s answer; the memory a mode has to spare is
  :class:`~omnia_infer.managed.modes.HostMemory`'s.
* Each mode lists every pinned model of each kind (``models[kind][mode]``), with the ones to
  recommend there and the one default, by the catalog's one rule
  (:class:`~omnia_infer.managed.pins.ModelCatalog`). Speech recognition runs on the GPU only
  through CUDA: in GPU mode on Metal, Vulkan or ROCm it runs on the CPU, and is judged by its CPU
  figures.
* ``recommended_models`` is 0.3's text-only listing, unchanged in shape, for older clients.
* ``selection`` is what is served, each model with its own mode
  (:class:`~omnia_infer.managed.selection_report.SelectionReport`).
"""

from __future__ import annotations

import importlib.util
from typing import Any, Iterable, Mapping, Optional, Sequence

from omnia_infer import __version__
from omnia_infer.config import AppConfig
from omnia_infer.devices import DEVICE_PROBES, DeviceProbe, Host, Support
from omnia_infer.managed.fetching.disk import DiskSpace
from omnia_infer.managed.home import ManagedHome
from omnia_infer.managed.llama_server import LlamaServerCheck, LlamaServerChoice, LlamaServers
from omnia_infer.managed.modes import HostMemory, ModeSupport
from omnia_infer.managed.pins import (
    CudaLibsPins,
    LlamaCppBuilds,
    ModeBudget,
    ModelCatalog,
    ModelPin,
)
from omnia_infer.managed.pins.models import KINDS, MODES
from omnia_infer.managed.selection_report import SelectionReport

_MIB = 1024 * 1024
#: The engine each kind of pinned model runs on.
ENGINES = {"text": "llamacpp", "stt": "faster_whisper"}


class ControlReason:
    """Why a caller may not change this server through ``PUT /setup``: stable codes."""

    NOT_MANAGED = "not_managed"
    NOT_ADMIN = "not_admin"

    TEXT = {
        NOT_MANAGED: "This server's models are set in its config file, not through the setup "
                     "API.",
        NOT_ADMIN: "This token may use the server but not change it; an admin token can.",
    }


class ModeRefused(Exception):
    """A mode a selection uses cannot run here: the kind of model it was chosen for ("" for the
    selection's own, with no model), the mode, and the support that says why."""

    def __init__(self, kind: str, mode: str, support: Support) -> None:
        where = f"the {kind} model's " if kind else ""
        super().__init__(f"{where}{mode} mode cannot run here: {support.reason} "
                         f"[{support.reason_code}]")
        self.kind, self.mode, self.support = kind, mode, support


class Capabilities:
    """The capability report for one host, from its probes and the pinned builds and models."""

    def __init__(self, probes: Sequence[type[DeviceProbe]], catalog: ModelCatalog,
                 builds: LlamaCppBuilds, *, host: Optional[Host] = None,
                 home: Optional[ManagedHome] = None, speech: Optional[bool] = None,
                 disk: Optional[DiskSpace] = None,
                 cuda_libs: Optional[CudaLibsPins] = None,
                 llamacpp_binary: Optional[str] = None,
                 check: Optional[LlamaServerCheck] = None) -> None:
        self.probes = sorted(probes, key=lambda p: p.priority)
        self.catalog = catalog
        self.builds = builds
        self.host = host or builds.host()
        self.home = home
        #: Whether the speech engine is installed; asked of this interpreter when not given.
        self.speech = self.speech_installed() if speech is None else speech
        self.disk = disk or DiskSpace()
        self.cuda_libs = cuda_libs or CudaLibsPins()
        if llamacpp_binary is None:  # the home's own choice
            selection = home.selection() if home is not None else None
            llamacpp_binary = selection.llamacpp_binary if selection is not None else ""
        #: The llama-server for each backend: the operator's own, or the pinned build.
        self.servers = LlamaServers(builds, self.host, llamacpp_binary, check)
        self.modes = ModeSupport(self.probes, self.host, self.servers, home)
        self.memory = HostMemory(self.probes)

    @staticmethod
    def speech_installed() -> bool:
        """Whether the speech-recognition engine (the ``stt`` extra) is installed here."""
        return importlib.util.find_spec("faster_whisper") is not None

    @classmethod
    def here(cls, home: Optional[ManagedHome] = None, *,
             llamacpp_binary: Optional[str] = None) -> Capabilities:
        """Every registered probe, the pinned builds and models, this machine; the llama-server
        ``llamacpp_binary`` names ("" for none), or when None, the one the home's config does."""
        import omnia_infer.platforms  # noqa: F401 - registers every probe

        return cls([probe for _, probe in DEVICE_PROBES.items()], ModelCatalog(),
                   LlamaCppBuilds(), home=home, llamacpp_binary=llamacpp_binary)

    def support(self, mode: str) -> Support:
        """Whether ``mode`` (``cpu`` or ``gpu``) can run here, on which backend, or why not."""
        return self.modes.support(mode)

    def supports(self, wanted: Iterable[tuple[str, str]]) -> dict[str, Support]:
        """Each mode ``wanted`` names (``(kind, mode)`` pairs, a selection's
        :meth:`~omnia_infer.managed.Selection.modes`), asked once each, all supported here.

        Raises:
            ModeRefused: the first that is not, with its kind and why.
        """
        supports: dict[str, Support] = {}
        for kind, mode in wanted:
            if mode not in supports:
                supports[mode] = self.support(mode)
            if not supports[mode].supported:
                raise ModeRefused(kind, mode, supports[mode])
        return supports

    def runs_on(self, pin: ModelPin, mode: str, gpu: Optional[Support] = None) -> str:
        """Where ``pin`` runs in ``mode`` (see :meth:`ModeSupport.runs_on`)."""
        return ModeSupport.runs_on(pin.engine, mode, gpu or self.support("gpu"))

    def report(self, *, current_mode: str, admin: Optional[bool] = None,
               mode_error: Optional[dict] = None, served: Optional[AppConfig] = None,
               on_gpu: Optional[Mapping[str, bool]] = None) -> dict[str, Any]:
        """The capability report (see the module docstring).

        Args:
            current_mode: The mode being served, or "" when none is.
            admin: Whether the token asking may change the server (``control``); None leaves
                ``control`` out, as the CLI does.
            mode_error: Why the configured mode could not be served, when the gateway fell back
                to the CPU.
            served: The config a gateway serves; without it, the home's own.
            on_gpu: Whether each model the gateway serves computes on a GPU, as it placed it.
        """
        answers = self.modes.answers()
        gpu = self.modes.gpu(answers)
        ram = self.memory.ram_mib()
        vram = ram if gpu.backend == "metal" else self.memory.vram_mib(answers)
        modes = {"cpu": self.modes.cpu(), "gpu": gpu}
        legacy = {"cpu": HostMemory.shared_budget(ram),
                  "gpu": HostMemory.shared_budget(ram) if gpu.backend == "metal"
                  else HostMemory.gpu_budget(vram)}
        present = frozenset(m.id for m in self.catalog.models()
                            if self.home and self.home.has_model(m))
        config = served if served is not None else (self.home.config() if self.home else None)
        managed, selection = SelectionReport(self.catalog).report(config, current_mode, on_gpu)
        report: dict[str, Any] = {
            "version": __version__,
            "managed": managed,
            "os": self.host.system,
            "arch": self.host.arch,
            "current_mode": current_mode,
            "modes": {mode: {**support.to_dict(), "engine_ready": self.engine_ready(support)}
                      for mode, support in modes.items()},
            "detected": [probe.registry_name for probe, answer in answers if answer.found],
            "memory": {"ram_mib": ram, "vram_mib": vram},
            "recommended_models": {
                mode: self.catalog.legacy_listing(mode, legacy[mode])
                if modes[mode].supported else [] for mode in modes},
            "models_present": [m.id for m in self.catalog.models() if m.id in present],
            "kinds": list(KINDS),
            "models": {kind: {mode: self._entries(kind, mode, modes, ram, vram, selection,
                                                  present) for mode in MODES}
                       for kind in KINDS},
            "engines": self._engines(modes, selection),
            "selection": selection,
            "mode_error": mode_error,
            "disk": {"free_mib": self._free_mib()},
        }
        if admin is not None:
            report["control"] = self.control(managed=managed, admin=admin)
        return report

    @staticmethod
    def control(*, managed: bool, admin: bool) -> dict[str, Any]:
        """Whether the asking token may change the server, and why not."""
        code = "" if managed and admin else (
            ControlReason.NOT_MANAGED if not managed else ControlReason.NOT_ADMIN)
        return {"can_setup": not code, "admin": admin, "reason_code": code,
                "reason": ControlReason.TEXT.get(code, "")}

    # --- the models ----------------------------------------------------------------------------
    def budget(self, kind: str, mode: str, gpu: Support, ram: int, vram: int) -> ModeBudget:
        """The memory ``kind`` has to spare in ``mode``, and where it runs there."""
        runs_on = ModeSupport.runs_on(ENGINES[kind], mode, gpu)
        if runs_on == "cpu" or gpu.backend == "metal":
            return ModeBudget(runs_on, HostMemory.shared_budget(ram))
        return ModeBudget(runs_on, HostMemory.gpu_budget(vram))

    def _entries(self, kind: str, mode: str, modes: dict[str, Support], ram: int, vram: int,
                 selection: dict[str, Any], present: frozenset[str]) -> list[dict]:
        if not modes[mode].supported:
            return []
        budget = self.budget(kind, mode, modes["gpu"], ram, vram)
        beside = 0
        if kind != "text":
            text, text_mode = self._text_model(mode, selection, modes["gpu"], ram, vram)
            text_budget = self.budget("text", text_mode, modes["gpu"], ram, vram)
            # One pool when both run on the same device, and always on Apple's unified memory,
            # where the GPU's text model and the CPU's speech model share the same RAM.
            shared = text_budget.runs_on == budget.runs_on or (
                "gpu" in (mode, text_mode) and modes["gpu"].backend == "metal")
            if text is not None and shared:
                beside = text.needs(text_budget.runs_on).needs_mib
        usable = self.speech if kind == "stt" else True
        return self.catalog.entries(kind, mode, budget, beside, present, usable=usable)

    def _text_model(self, mode: str, selection: dict[str, Any], gpu: Support, ram: int,
                    vram: int) -> tuple[Optional[ModelPin], str]:
        """The text model that would run beside a speech model in ``mode``, and its own mode:
        the one selected, in the mode chosen for it, else ``mode``'s default."""
        chosen = selection["choices"]["text"]
        if chosen is not None:
            try:
                return self.catalog.get(chosen["model"]), chosen["mode"]
            except KeyError:
                pass  # a hand config's own model: not one of ours to measure
        budget = self.budget("text", mode, gpu, ram, vram)
        return self.catalog.default("text", mode, budget), mode

    def _engines(self, modes: dict[str, Support], selection: dict[str, Any]) -> dict[str, Any]:
        """``llamacpp`` is the llama.cpp server of the text model's mode (the selection's mode
        with none chosen)."""
        text = selection["choices"]["text"]
        mode = text["mode"] if text is not None else selection.get("mode")
        mode = mode if mode in MODES else "cpu"
        llamacpp = self.llama_server(mode, modes[mode])
        return {
            "llamacpp": llamacpp.to_dict(self.engine_ready(modes[mode])) if llamacpp
            else {"installed": False, "source": ""},
            "faster_whisper": {"installed": self.speech,
                               "gpu": "cuda" if modes["gpu"].backend == "cuda" else "",
                               "gpu_libs_ready": self.gpu_libs_ready()},
        }

    def gpu_libs_ready(self) -> bool:
        """Whether the CUDA libraries speech recognition loads on NVIDIA are in the home."""
        libs = self.cuda_libs.find(self.host)
        return bool(libs and self.home and self.home.has_cuda_libs(libs))

    def _free_mib(self) -> Optional[int]:
        if self.home is None:
            return None
        try:
            return self.disk.free(self.home.root) // _MIB
        except OSError:
            return None

    # --- the modes -----------------------------------------------------------------------------
    def llama_server(self, mode: str,
                     support: Optional[Support] = None) -> Optional[LlamaServerChoice]:
        """The llama-server ``mode`` runs its text models on, or why it has none (see
        :meth:`ModeSupport.llama_server`)."""
        return self.modes.llama_server(mode, support)

    def engine_ready(self, support: Support) -> bool:
        """Whether ``support``'s llama-server is here (see :meth:`ModeSupport.engine_ready`)."""
        return self.modes.engine_ready(support)
