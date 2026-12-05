"""What this machine can run as a managed install: ``GET /capabilities`` and
``omnia-infer capabilities --json`` both answer :meth:`Capabilities.report`.

* CPU mode runs wherever a llama-server can run on the CPU: a pinned CPU build for the OS and
  architecture that this machine's glibc can load, or the operator's own
  (:mod:`~omnia_infer.managed.llama_server`).
* GPU mode asks every probe, in priority order, whether its hardware can run a llama-server. The
  first that can is the backend. An NVIDIA GPU that is found but cannot (no driver, a driver too
  old, a glibc too old for the CUDA build) is the answer itself: that mode is not supported, and
  the GPU is never run through another backend instead. Otherwise, when none can, the answer is
  the most useful refusal: hardware that was found with no llama-server that runs (none pinned, a
  glibc older than the build needs, an operator's server that is not there), then hardware found
  but unusable (a missing Vulkan driver, an Intel Mac), then "no GPU".
* Every answer comes from cheap checks (the driver's and glibc's versions, files), never from
  starting a llama-server, and before anything is downloaded.
* Each mode lists every pinned model of each kind (``models[kind][mode]``), with the ones to
  recommend there and the one default, by the catalog's one rule
  (:class:`~omnia_infer.managed.pins.catalog.ModelCatalog`). The memory a mode has to spare is
  half the RAM on the CPU and on Apple's unified memory, and a discrete GPU's memory less a
  reserve. Speech recognition runs on the GPU only through CUDA: in GPU mode on Metal, Vulkan or
  ROCm it runs on the CPU, and is judged by its CPU figures.
* ``recommended_models`` is 0.3's text-only listing, unchanged in shape, for older clients.
"""

from __future__ import annotations

import importlib.util
from typing import Any, Optional, Sequence

from omnia_infer import __version__
from omnia_infer.config import AppConfig
from omnia_infer.devices import DEVICE_PROBES, DeviceError, DeviceProbe, Host, Reason, Support
from omnia_infer.managed.fetching.disk import DiskSpace
from omnia_infer.managed.home import ManagedHome
from omnia_infer.managed.llama_server import LlamaServerCheck, LlamaServerChoice, LlamaServers
from omnia_infer.managed.pins import (
    CudaLibsPins,
    LlamaCppBuilds,
    ModeBudget,
    ModelCatalog,
    ModelPin,
)
from omnia_infer.managed.pins.catalog import KINDS, MODES

#: What a discrete GPU keeps for itself and the desktop beyond a model's own needs.
_GPU_RESERVE_MIB = 1024
_MIB = 1024 * 1024
#: The engine each kind of pinned model runs on.
ENGINES = {"text": "llamacpp", "stt": "faster_whisper"}
#: Probes whose hardware, once found, decides GPU mode: an NVIDIA GPU that cannot run the CUDA
#: build is reported as such, not run through Vulkan in its place.
_NO_SUBSTITUTE = frozenset({"nvidia"})


class ControlReason:
    """Why a caller may not change this server through ``PUT /setup``: stable codes."""

    NOT_MANAGED = "not_managed"
    NOT_ADMIN = "not_admin"

    TEXT = {
        NOT_MANAGED: "This server's models are set in its config file, not through the setup "
                     "API.",
        NOT_ADMIN: "This token may use the server but not change it; an admin token can.",
    }


def speech_installed() -> bool:
    """Whether the speech-recognition engine (the ``stt`` extra) is installed here."""
    return importlib.util.find_spec("faster_whisper") is not None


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
        self.speech = speech_installed() if speech is None else speech
        self.disk = disk or DiskSpace()
        self.cuda_libs = cuda_libs or CudaLibsPins()
        if llamacpp_binary is None:  # the home's own choice
            selection = home.selection() if home is not None else None
            llamacpp_binary = selection.llamacpp_binary if selection is not None else ""
        #: The llama-server for each backend: the operator's own, or the pinned build.
        self.servers = LlamaServers(builds, self.host, llamacpp_binary, check)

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
        if mode == "cpu":
            return self._cpu()
        if mode == "gpu":
            return self._gpu(self._answers())
        raise ValueError(f"no mode {mode!r}; the modes are cpu and gpu")

    def runs_on(self, pin: ModelPin, mode: str, gpu: Optional[Support] = None) -> str:
        """Where ``pin`` runs in ``mode``: ``gpu`` for a text model on any supported GPU, and
        for a speech model only on CUDA (CTranslate2 has no Metal, Vulkan or ROCm build)."""
        return self._runs_on(pin.engine, mode, gpu or self.support("gpu"))

    @staticmethod
    def _runs_on(engine: str, mode: str, gpu: Support) -> str:
        if mode == "cpu":
            return "cpu"
        if engine == "faster_whisper" and gpu.backend != "cuda":
            return "cpu"
        return "gpu"

    def report(self, *, current_mode: str, admin: Optional[bool] = None,
               mode_error: Optional[dict] = None,
               served: Optional[AppConfig] = None) -> dict[str, Any]:
        """The capability report (see the module docstring).

        Args:
            current_mode: The mode being served, or "" when none is.
            admin: Whether the token asking may change the server (``control``); None leaves
                ``control`` out, as the CLI does.
            mode_error: Why the configured mode could not be served, when the gateway fell back
                to the CPU.
            served: The config a gateway serves; without it, the home's own.
        """
        answers = self._answers()
        gpu = self._gpu(answers)
        ram = self._ram_mib()
        vram = ram if gpu.backend == "metal" else self._vram_mib(answers)
        modes = {"cpu": self._cpu(), "gpu": gpu}
        legacy = {"cpu": self._shared_budget(ram),
                  "gpu": self._shared_budget(ram) if gpu.backend == "metal"
                  else self._gpu_budget(vram)}
        present = frozenset(m.id for m in self.catalog.models()
                            if self.home and self.home.has_model(m))
        managed, selection = self._selection(served, current_mode)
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

    # --- the selection and the models ----------------------------------------------------------
    def _selection(self, served: Optional[AppConfig],
                   current_mode: str) -> tuple[bool, dict[str, Any]]:
        """Whether the server is managed, and what it serves: its ``[managed]`` choice, or for
        a config written by hand, its models' ids."""
        config = served if served is not None else (self.home.config() if self.home else None)
        if config is None:
            return False, {"mode": current_mode, "text": "", "stt": []}
        if config.managed is not None:
            return True, {"mode": config.managed.mode, "text": config.managed.text,
                          "stt": list(config.managed.stt)}
        texts = [m.id for m in config.models_of("text")]
        return False, {"mode": current_mode, "text": texts[0] if texts else "",
                       "stt": [m.id for m in config.models_of("stt")]}

    def budget(self, kind: str, mode: str, gpu: Support, ram: int, vram: int) -> ModeBudget:
        """The memory ``kind`` has to spare in ``mode``, and where it runs there."""
        runs_on = self._runs_on(ENGINES[kind], mode, gpu)
        if runs_on == "cpu" or gpu.backend == "metal":
            return ModeBudget(runs_on, self._shared_budget(ram))
        return ModeBudget(runs_on, self._gpu_budget(vram))

    def _entries(self, kind: str, mode: str, modes: dict[str, Support], ram: int, vram: int,
                 selection: dict[str, Any], present: frozenset[str]) -> list[dict]:
        if not modes[mode].supported:
            return []
        budget = self.budget(kind, mode, modes["gpu"], ram, vram)
        beside = 0
        if kind != "text":
            text = self._text_model(mode, selection, modes["gpu"], ram, vram)
            text_budget = self.budget("text", mode, modes["gpu"], ram, vram)
            # One pool when both run on the same device, and always on Apple's unified memory,
            # where the GPU's text model and the CPU's speech model share the same RAM.
            shared = text_budget.runs_on == budget.runs_on or (
                mode == "gpu" and modes["gpu"].backend == "metal")
            if text is not None and shared:
                beside = text.needs(text_budget.runs_on).needs_mib
        usable = self.speech if kind == "stt" else True
        return self.catalog.entries(kind, mode, budget, beside, present, usable=usable)

    def _text_model(self, mode: str, selection: dict[str, Any], gpu: Support, ram: int,
                    vram: int) -> Optional[ModelPin]:
        """The text model that would run beside a speech model in ``mode``: the one selected
        for that mode, else the mode's default."""
        try:
            if selection.get("text") and selection.get("mode") == mode:
                return self.catalog.get(selection["text"])
        except KeyError:
            pass  # a hand config's own model: not one of ours to measure
        return self.catalog.default("text", mode, self.budget("text", mode, gpu, ram, vram))

    def _engines(self, modes: dict[str, Support], selection: dict[str, Any]) -> dict[str, Any]:
        mode = selection.get("mode") if selection.get("mode") in MODES else "cpu"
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
        """The llama-server ``mode`` runs its text models on, or why it has none; None for a GPU
        mode with no usable hardware, which needs no server to say so."""
        support = support or self.support(mode)
        if support.supported:
            return self.servers.choose(support.backend)
        if mode == "cpu":
            return self.servers.choose("cpu")
        for probe, answer in self._raw_answers():
            if answer.supported:
                return self.servers.choose(answer.backend)
            if answer.found and probe.registry_name in _NO_SUBSTITUTE:
                return None
        return None

    def _raw_answers(self) -> list[tuple[type[DeviceProbe], Support]]:
        """Each GPU probe's answer about its hardware alone, before a llama-server is chosen."""
        return [(probe, probe.support(self.host))
                for probe in self.probes if probe.registry_name != "cpu"]

    def _answers(self) -> list[tuple[type[DeviceProbe], Support]]:
        return [(probe, self._buildable(answer)) for probe, answer in self._raw_answers()]

    def _cpu(self) -> Support:
        return self.servers.choose("cpu").refusal or Support.ready("cpu")

    def _buildable(self, answer: Support) -> Support:
        """``answer``, refused when no llama-server can run on the backend it found."""
        if answer.supported:
            return self.servers.choose(answer.backend).refusal or answer
        return answer

    @staticmethod
    def _gpu(answers: list[tuple[type[DeviceProbe], Support]]) -> Support:
        for probe, answer in answers:
            if answer.supported or (answer.found and probe.registry_name in _NO_SUBSTITUTE):
                return answer
        found = [answer for _probe, answer in answers if answer.found]
        no_build = [answer for answer in found if answer.reason_code in Reason.ENGINE]
        return (no_build or found or [Support.absent()])[0]

    def engine_ready(self, support: Support) -> bool:
        """Whether ``support``'s llama-server is here: the operator's own (there and
        executable), or the pinned build, fetched."""
        if not support.supported:
            return False
        choice = self.servers.choose(support.backend)
        if choice.local is not None:
            return True
        return bool(choice.build and self.home and self.home.has_build(choice.build))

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
