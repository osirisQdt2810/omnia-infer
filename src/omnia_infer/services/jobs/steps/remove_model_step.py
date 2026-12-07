"""``RemoveModelStep``: a model's weights (when no mode keeps them any more), then prune the
engine envs nothing prepared needs any more."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from omnia_infer.services.jobs.steps.job_step import JobStep

if TYPE_CHECKING:
    from pathlib import Path

    from omnia_infer.inference.install.state.models import ModelLibrary
    from omnia_infer.inference.serving import ModelManager
    from omnia_infer.services.admin.engine_service import EngineService
    from omnia_infer.services.jobs.job import CancelToken
    from omnia_infer.services.jobs.monotonic_progress import MonotonicProgress


class RemoveModelStep(JobStep):
    def __init__(self, model_id: str, mode: Optional[str], part: str,
                model_manager: "ModelManager", library: "ModelLibrary",
                engine_service: "EngineService", weights_dir: "Path") -> None:
        self.model_id = model_id
        self.mode = mode
        self.part = part
        self.model_manager = model_manager
        self.library = library
        self.engine_service = engine_service
        self.weights_dir = weights_dir

    async def run(self, progress: "MonotonicProgress", cancel: "CancelToken") -> None:
        if self.part in ("env", "all"):
            pool = self.model_manager.unregister(self.model_id)
            if pool is not None:
                await pool.stop_all(f"removing {self.part} for {self.model_id!r}")
        self.library.remove(self.model_id, mode=self.mode, part=self.part)
        if self.part in ("weights", "all") and not self.library.entry(self.model_id
                                                                       ).weights_present:
            import shutil

            shutil.rmtree(self.weights_dir, ignore_errors=True)
        progress.set(60.0)
        if self.part in ("env", "all"):
            self.engine_service.prune()
        progress.set(100.0)
