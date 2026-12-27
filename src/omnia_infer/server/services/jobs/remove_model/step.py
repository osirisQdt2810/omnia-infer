"""``RemoveModelStep``: engine envs (every model on that engine loses them), then a model's
weights — each model that runs on what goes is stopped first, in every mode it runs in; the
weights folder is measured before it is deleted, so the job says what it freed.

Holds: ``EnvRemoval``, ``RemoveModelStep``.
"""

from __future__ import annotations

import dataclasses
import shutil
from typing import TYPE_CHECKING

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.inference.install.disk_space import DiskSpace
from omnia_infer.server.services.jobs.board import JobStep

if TYPE_CHECKING:
    from pathlib import Path

    from omnia_infer.inference.install.state.models import ModelLibrary
    from omnia_infer.inference.serving.model_manager import ModelManager
    from omnia_infer.inference.serving.replicas.pool import WorkerPool
    from omnia_infer.server.services.admin.engines import EngineService
    from omnia_infer.server.services.jobs.board import CancelToken, MonotonicProgress


@dataclasses.dataclass(frozen=True)
class EnvRemoval:
    """One engine's env for one mode, and every catalog model that resolves to it there (the
    removed model included): each one registered in that mode is stopped first."""

    engine: str
    mode: str
    model_ids: tuple[str, ...]


class RemoveModelStep(JobStep):
    def __init__(self, model_id: str, part: str, env_removals: tuple[EnvRemoval, ...],
                model_manager: "ModelManager", library: "ModelLibrary",
                engine_service: "EngineService", weights_dir: "Path") -> None:
        self.model_id = model_id
        self.part = part
        self.env_removals = env_removals
        self.model_manager = model_manager
        self.library = library
        self.engine_service = engine_service
        self.weights_dir = weights_dir

    async def run(self, progress: "MonotonicProgress", cancel: "CancelToken") -> None:
        for removal in self.env_removals:
            for model_id in removal.model_ids:
                pool = self.model_manager.unregister(ModelRef(model_id, Mode(removal.mode)))
                await self._stop([pool] if pool else [], f"removing the {removal.engine} "
                                                         f"{removal.mode} env")
            self.engine_service.remove_env(removal.engine, removal.mode)
        progress.set(60.0)
        if self.part in ("weights", "all"):
            # Its weights serve every mode: stopped in whatever modes it runs in.
            await self._stop(self.model_manager.unregister_all(self.model_id),
                             "removing its weights")
            self.freed_mib = round(DiskSpace.used(self.weights_dir) / 1_000_000)
            self.library.remove_weights(self.model_id)
            shutil.rmtree(self.weights_dir, ignore_errors=True)
        progress.set(100.0)

    async def _stop(self, pools: "list[WorkerPool]", why: str) -> None:
        for pool in pools:
            await pool.stop_all(f"{why} (for {self.model_id!r})")
