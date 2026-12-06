"""``EngineService``: engines' support + install records (read-only diagnostics, D6).

``prune()`` removes an engine env no prepared model needs any more.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from omnia_infer_client.schemas.admin.engines import EngineInfo, EngineModeSupport
from omnia_infer_client.schemas.common import Mode

from omnia_infer.engines import ENGINES

if TYPE_CHECKING:
    from pathlib import Path

    from omnia_infer.environment import Environment
    from omnia_infer.install import EngineUninstaller, InstallRecord, ModelLibrary


class EngineService:
    def __init__(self, install_record: "InstallRecord", model_library: "ModelLibrary",
                uninstaller: "EngineUninstaller", engines_root: "Path") -> None:
        self.install_record = install_record
        self.model_library = model_library
        self.uninstaller = uninstaller
        self.engines_root = engines_root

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

    def prune(self) -> list[str]:
        """Delete every engine env no prepared model needs any more; the engine names removed."""
        in_use = self.model_library.engines_in_use()
        removed = []
        for name in self.install_record.read():
            if name not in in_use:
                self.uninstaller.uninstall(self.engines_root / name)
                self.install_record.remove(name)
                removed.append(name)
        return removed
