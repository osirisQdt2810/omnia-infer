"""``EngineService``: engines' support + install records (read-only diagnostics, D6).

An engine's install for a mode IS the environment of every model that resolves to it in that
mode (every Whisper size on faster_whisper, say): :meth:`EngineService.env_state` reads it,
:meth:`EngineService.remove_env` removes it for all of them at once.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from omnia_infer.client.schemas.admin.engines import EngineInfo, EngineModeSupport
from omnia_infer.client.schemas.values import Mode
from omnia_infer.engines.registry import ENGINES
from omnia_infer.library.install.env import LockSelector

if TYPE_CHECKING:
    from pathlib import Path

    from omnia_infer.coordinator.model_manager import ModelManager
    from omnia_infer.core.devices.compatibility.environment import Environment
    from omnia_infer.engines.builds.requirements import InstallPlan
    from omnia_infer.library.install import EngineUninstaller
    from omnia_infer.library.install.state import InstallRecord


class EngineService:
    def __init__(self, install_record: "InstallRecord", uninstaller: "EngineUninstaller",
                engines_root: "Path", model_manager: "ModelManager") -> None:
        self.install_record = install_record
        self.uninstaller = uninstaller
        self.engines_root = engines_root
        self.model_manager = model_manager

    def list(self, env: "Environment") -> list[EngineInfo]:
        records = self.install_record.read()
        out = []
        for name, engine_cls in ENGINES.items():
            modes = {}
            for mode in (Mode.CPU, Mode.GPU):
                support = engine_cls().support(mode, env)
                entry = records.get(name)
                installed = entry is not None and mode.value in entry.modes
                modes[mode.value] = EngineModeSupport(
                    supported=support.supported, reason_code=support.reason_code,
                    reason=support.reason, backend=name, installed=installed)
            out.append(EngineInfo(name=name, kind=engine_cls.kind.value,
                                  label=engine_cls.label, modes=modes))
        return out

    def env_state(self, engine: str, mode: Mode, env: "Environment",
                 plan: "Optional[InstallPlan]" = None) -> str:
        """``engine``'s environment in ``mode``, for every model that resolves to it there:
        ``prepared`` (recorded with this plan's own lock, or an operator's adopted binary,
        which has no lock to compare), ``update_available`` (recorded with another lock) or
        ``not_prepared``. ``plan``: its install plan, when the caller already built it."""
        entry = self.install_record.read().get(engine)
        if entry is None or mode.value not in entry.modes:
            return "not_prepared"
        if entry.env == "operator":
            return "prepared"
        plan = plan or ENGINES.get(engine)().requirements(mode, env)
        same = entry.lock_sha256 == LockSelector().fingerprint(plan)
        return "prepared" if same else "update_available"

    def remove_env(self, engine: str, mode: str) -> bool:
        """Drop ``engine``'s ``mode``: EVERY model on that engine is ``not_prepared`` in it from
        now on. The env folder (one per engine, shared by its modes) is deleted once no mode of
        it is recorded, unless a live pool still runs on it — a hand-config model (§2.9) is
        served without the record, so the record alone would delete its running replica's env
        out from under it. Whether the folder was deleted."""
        self.install_record.remove(engine, mode)
        if (engine in self.install_record.read()
                or engine in self.model_manager.engines_in_use()):
            return False
        self.uninstaller.uninstall(self.engines_root / engine)
        return True
