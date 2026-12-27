"""``EnsureEngineStep``: the engine's requirements for a mode — skipped when its
``InstallRecord`` already has them. An engine that cannot run here (``CannotImport``) is recorded
as that, and the model's next one installed instead. Runs ONLY inside ``prepare`` (§2.6, D7): it
never fetches a model's weights."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Callable

from omnia_infer.coordinator.admin.jobs.base import JobStep
from omnia_infer.library.install.engine import CannotImport
from omnia_infer.library.install.env import LockSelector

if TYPE_CHECKING:
    from omnia_infer.coordinator.admin.jobs.base import CancelToken, MonotonicProgress
    from omnia_infer.core.devices.compatibility.environment import Environment
    from omnia_infer.library.install.engine import EngineInstaller
    from omnia_infer.library.install.state.engines import InstallRecord

_LOG = logging.getLogger(__name__)


class EnsureEngineStep(JobStep):
    def __init__(self, engine_name: str, mode: str, env: "Environment",
                installer: "EngineInstaller", install_record: "InstallRecord",
                server_version: str, *, next_engine: Callable[[], str] = lambda: "") -> None:
        """``next_engine()``: the one that runs the model where ``engine_name`` cannot, asked once
        that is recorded; "" for none."""
        self.engine_name = engine_name
        self.mode = mode
        self.env = env
        self.installer = installer
        self.install_record = install_record
        self.server_version = server_version
        self.next_engine = next_engine

    async def run(self, progress: "MonotonicProgress", cancel: "CancelToken") -> None:
        while True:
            try:
                await self._ensure(progress, cancel)
                return
            except CannotImport as exc:
                self.install_record.mark_unable(self.engine_name, str(exc))
                other = self.next_engine()
                if not other:
                    raise
                _LOG.warning("%s cannot run here (%s); %s is prepared instead", self.engine_name,
                             exc, other)
                self.engine_name = other

    async def _ensure(self, progress: "MonotonicProgress", cancel: "CancelToken") -> None:
        from omnia_infer.client.schemas.values import Mode
        from omnia_infer.engines.registry import ENGINES

        engine = ENGINES.get(self.engine_name)()
        if self.env.operator_binaries.get(self.engine_name):
            # An operator's own binary (D7) waives this engine's own install entirely — not
            # only its "needs" (PlatformBuild.overridable_by): there is nothing left to build.
            self.install_record.adopt(self.engine_name, (self.mode,), self.server_version,
                                      env="operator")
            progress.set(100.0)
            return
        plan = engine.requirements(Mode(self.mode), self.env)
        fingerprint = LockSelector().fingerprint(plan)
        if not self.install_record.is_installed(self.engine_name, self.mode, fingerprint):
            def install() -> None:
                self.installer.install(
                    self.engine_name, plan, self.env,
                    progress=lambda done, total: progress.weighted(done, total, base=0, span=100),
                    cancelled=lambda: cancel.cancelled)

            await asyncio.to_thread(install)
            self.install_record.mark_installed(self.engine_name, self.mode, fingerprint,
                                               self.server_version)
        progress.set(100.0)
