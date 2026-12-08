"""``RemoveModelStep``: engine envs (every model on that engine loses them), then a model's
weights.

Holds: ``EnvRemoval``, ``RemoveModelStep``.
"""

from __future__ import annotations

import dataclasses
import shutil
from typing import TYPE_CHECKING

from omnia_infer.server.services.jobs.board import JobStep

if TYPE_CHECKING:
    from pathlib import Path

    from omnia_infer.inference.install.state.models import ModelLibrary
    from omnia_infer.inference.serving import ModelManager
    from omnia_infer.server.services.admin.engines import EngineService
    from omnia_infer.server.services.jobs.board import CancelToken, MonotonicProgress


@dataclasses.dataclass(frozen=True)
class EnvRemoval:
    """One engine's env for one mode, and every catalog model that resolves to it there (the
    removed model included): each one served in that mode right now is stopped first."""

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
            served = self.model_manager.on_gpu()
            for model_id in removal.model_ids:
                if model_id in served and served[model_id] == (removal.mode == "gpu"):
                    await self._stop(model_id, f"removing the {removal.engine} "
                                               f"{removal.mode} env")
            self.engine_service.remove_env(removal.engine, removal.mode)
        progress.set(60.0)
        if self.part in ("weights", "all"):
            # Its weights serve every mode: stopped whatever mode it is served in.
            await self._stop(self.model_id, "removing its weights")
            self.library.remove_weights(self.model_id)
            shutil.rmtree(self.weights_dir, ignore_errors=True)
        progress.set(100.0)

    async def _stop(self, model_id: str, why: str) -> None:
        pool = self.model_manager.unregister(model_id)
        if pool is not None:
            await pool.stop_all(f"{why} (for {self.model_id!r})")
