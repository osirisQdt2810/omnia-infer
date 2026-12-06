"""``V05Capabilities``: ``GET /capabilities`` the way 0.3-0.5 Omnia reads it (:mod:`omnia.core.
runtime.omnia_infer.report.capabilities`), built from 0.6's own services.

A 0.6 server has no single "the mode": ``modes`` here is ``llamacpp``'s own CPU/GPU support
(0.3-0.5 never ran a second text engine, so that was always what "modes" meant), and every
model's listing carries its OWN mode (``per_model``), which a ``version`` of ``0.6.0`` already
tells a 0.5 reader to expect.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from omnia_infer.auth import TokenHolder
    from omnia_infer.environment import Environment
    from omnia_infer.services.admin import EngineService, MachineService, ModelLibraryService
    from omnia_infer.services.admin.selection_service import SelectionService

#: The kinds 0.3-0.5 Omnia reads from a capability report.
_KINDS = ("text", "image", "stt")
_MODES = ("cpu", "gpu")


class V05Capabilities:
    def __init__(self, machine: "MachineService", engines: "EngineService",
                library: "ModelLibraryService", selection: "SelectionService",
                version: str) -> None:
        self.machine = machine
        self.engines = engines
        self.library = library
        self.selection = selection
        self.version = version

    def build(self, env: "Environment", holder: Optional["TokenHolder"]) -> dict[str, Any]:
        report = self.machine.report()
        # Every model this machine could run (for models_present/disk — weights present is a
        # different question from env-prepared, §2.6) vs. only what is actually choosable
        # right now (0.5's own "models": picking an unprepared one is model_not_prepared).
        listing = self.library.list(env, show_all=True)
        prepared_listing = self.library.list(env, show_all=True, prepared=True)
        by_kind: dict[str, dict[str, list]] = {kind: {m: [] for m in _MODES} for kind in _KINDS}
        for model in prepared_listing.models:
            if model.kind not in by_kind:
                continue
            for mode_name, state in model.modes.items():
                by_kind[model.kind][mode_name].append(self._entry(model, mode_name, state))
        text_engine = self._text_engine_modes(env)
        current = self.selection.current()
        is_admin = bool(holder and holder.admin)
        return {
            "version": self.version,
            "managed": True,
            "os": report.os,
            "arch": report.arch,
            "current_mode": (current.text.mode if current.text else "") or "cpu",
            "modes": text_engine,
            "kinds": [k for k in _KINDS if any(by_kind[k].values())],
            "models": by_kind,
            "models_present": [m.id for m in listing.models
                               if any(s.weights == "present" for s in m.modes.values())],
            "engines": {"faster_whisper": {"installed": self._faster_whisper_installed(env)}},
            "selection": self.selection_payload(current),
            "control": {"can_setup": is_admin, "admin": is_admin,
                       "reason_code": "" if is_admin else "not_admin",
                       "reason": "" if is_admin else
                       "This key cannot change the server; paste an admin key."},
            "disk": {"free_mib": listing.disk.free_mib},
        }

    def _text_engine_modes(self, env: "Environment") -> dict[str, dict]:
        # 0.5's "backend" named the hardware llama.cpp was BUILT for (cpu/cuda/metal/...), never
        # the engine (D6): the GPU row's own backend is this machine's accelerator family.
        backend_of = {"cpu": "cpu", "gpu": env.platform.accelerator}
        for info in self.engines.list(env):
            if info.name != "llamacpp":
                continue
            return {mode: {"supported": s.supported, "backend": backend_of.get(mode, ""),
                          "engine_ready": s.installed, "reason_code": s.reason_code,
                          "reason": s.reason} for mode, s in info.modes.items()}
        return {mode: {"supported": False} for mode in _MODES}

    def _faster_whisper_installed(self, env: "Environment") -> bool:
        for info in self.engines.list(env):
            if info.name == "faster_whisper":
                return any(s.installed for s in info.modes.values())
        return False

    @staticmethod
    def _entry(model, mode: str, state) -> dict[str, Any]:
        return {"id": model.id, "kind": model.kind, "size_mb": model.size_mib,
               "needs_mib": state.needs_mib,
               "fits": None if state.availability == "no_build" else
               state.availability != "blocked",
               "viable": state.viable, "recommended": state.recommended,
               "default": state.default, "present": state.weights == "present",
               "runs_on": "", "licence": model.licence, "language": model.language}

    @staticmethod
    def selection_payload(selection) -> dict[str, Any]:
        choices: dict[str, Any] = {}
        on_gpu: list[str] = []
        if selection.text is not None:
            choices["text"] = {"model": selection.text.model, "mode": selection.text.mode}
            if selection.text.mode == "gpu":
                on_gpu.append(selection.text.model)
        if selection.image is not None:
            choices["image"] = {"model": selection.image.model, "mode": selection.image.mode}
            if selection.image.mode == "gpu":
                on_gpu.append(selection.image.model)
        if selection.stt:
            choices["stt"] = [{"model": c.model, "mode": c.mode} for c in selection.stt]
            on_gpu += [c.model for c in selection.stt if c.mode == "gpu"]
        return {"choices": choices, "on_gpu": on_gpu}
