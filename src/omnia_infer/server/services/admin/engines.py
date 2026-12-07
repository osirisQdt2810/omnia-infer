"""``EngineService``: engines' support + install records (read-only diagnostics, D6).

``prune()`` removes an engine env no prepared model needs any more.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from omnia_infer_client.schemas.admin.engines import EngineInfo, EngineModeSupport
from omnia_infer_client.schemas.common import Mode

from omnia_infer.inference.engines import ENGINES

if TYPE_CHECKING:
    from pathlib import Path

    from omnia_infer.devices.machine import Environment
    from omnia_infer.inference.install import EngineUninstaller
    from omnia_infer.inference.install.state import InstallRecord, ModelLibrary
    from omnia_infer.inference.serving import ModelManager


class EngineService:
    def __init__(self, install_record: "InstallRecord", model_library: "ModelLibrary",
                uninstaller: "EngineUninstaller", engines_root: "Path",
                model_manager: "ModelManager") -> None:
        self.install_record = install_record
        self.model_library = model_library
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

    def prune(self) -> list[str]:
        """Delete every engine env no prepared model needs any more; the engine names removed.

        "In use" is the prepared library's own bookkeeping OR a pool live in ``ModelManager``
        right now: a hand-config model (§2.9) is served without ever touching the library, so
        the library alone would miss it and prune its running worker's own env out from
        under it."""
        in_use = self.model_library.engines_in_use() | self.model_manager.engines_in_use()
        removed = []
        for name in self.install_record.read():
            if name not in in_use:
                self.uninstaller.uninstall(self.engines_root / name)
                self.install_record.remove(name)
                removed.append(name)
        return removed
