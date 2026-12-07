"""``EnsureEngineStep``: the engine's requirements for a mode — skipped when its
``InstallRecord`` already has them. Runs ONLY inside ``prepare`` (§2.6, D7): it never fetches a
model's weights."""

from __future__ import annotations

import asyncio
import hashlib
from typing import TYPE_CHECKING, Callable, Optional

from omnia_infer.services.jobs.steps.job_step import JobStep

if TYPE_CHECKING:
    from omnia_infer.devices.machine import Environment
    from omnia_infer.inference.install.engine import EngineInstaller
    from omnia_infer.inference.install.state.engines import InstallRecord
    from omnia_infer.services.jobs.job import CancelToken
    from omnia_infer.services.jobs.monotonic_progress import MonotonicProgress


def lock_fingerprint(plan) -> str:
    """The install plan's own fingerprint: a ``PipLockRequirement`` step's real lock file,
    hashed by its own bytes (so regenerating the SAME lock with ``scripts/lock_engines.py``
    never looks like an update, and a changed one always does); any other step (a binary, GPU
    libraries, a Python range) is pinned by its own URL and SHA-256 already, so its ``repr`` is
    as stable a fingerprint as the lock file's bytes would be."""
    from omnia_infer.inference.engines.requirements import PipLockRequirement
    from omnia_infer.inference.install.env.builder import LockSelector

    selector = LockSelector()
    digest = hashlib.sha256()
    for step in plan.steps:
        if isinstance(step, PipLockRequirement):
            path = selector.path_for(step.engine, step.os, step.arch, step.accelerator)
            try:
                digest.update(path.read_bytes())
                continue
            except OSError:
                pass  # no lock on disk (a fake selector in a test): fall back to repr, below
        digest.update(repr(step).encode("utf-8"))
    return digest.hexdigest()


class EnsureEngineStep(JobStep):
    def __init__(self, engine_name: str, mode: str, env: "Environment",
                installer: "EngineInstaller", install_record: "InstallRecord",
                server_version: str, on_success: Optional[Callable[[], None]] = None) -> None:
        self.engine_name = engine_name
        self.mode = mode
        self.env = env
        self.installer = installer
        self.install_record = install_record
        self.server_version = server_version
        #: Called once the engine env is ready (installed just now, or already was): lets the
        #: caller mark the MODEL prepared in this mode, without a second JobStep for it.
        self.on_success = on_success

    async def run(self, progress: "MonotonicProgress", cancel: "CancelToken") -> None:
        from omnia_infer_client.schemas.common import Mode

        from omnia_infer.inference.engines import ENGINES

        engine = ENGINES.get(self.engine_name)()
        if self.env.operator_binaries.get(self.engine_name):
            # An operator's own binary (D7) waives this engine's own install entirely — not
            # only its "needs" (PlatformBuild.overridable_by): there is nothing left to build.
            self.install_record.adopt(self.engine_name, (self.mode,), self.server_version,
                                      env="operator")
            progress.set(100.0)
            if self.on_success is not None:
                self.on_success()
            return
        plan = engine.requirements(Mode(self.mode), self.env)
        fingerprint = lock_fingerprint(plan)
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
        if self.on_success is not None:
            self.on_success()
