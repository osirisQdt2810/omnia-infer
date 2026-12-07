"""``WarmStep``: load the newly-selected models now, so the first real request is not the one
that pays the cold start."""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Sequence

from omnia_infer.services.jobs.steps.job_step import JobStep

if TYPE_CHECKING:
    from omnia_infer.inference.serving import ModelManager
    from omnia_infer.services.jobs.job import CancelToken
    from omnia_infer.services.jobs.monotonic_progress import MonotonicProgress


class WarmStep(JobStep):
    def __init__(self, model_manager: "ModelManager", model_ids: Sequence[str],
                load: bool = True) -> None:
        self.model_manager = model_manager
        self.model_ids = model_ids
        self.load = load

    async def run(self, progress: "MonotonicProgress", cancel: "CancelToken") -> None:
        if not self.load:
            progress.set(100.0)
            return
        total = len(self.model_ids) or 1
        for index, model_id in enumerate(self.model_ids):
            if cancel.cancelled:
                return
            # A failed warm-up is reported in /status, not raised here.
            with contextlib.suppress(Exception):
                await self.model_manager.forward(model_id, "GET", "/health", b"", {})
            progress.weighted(index + 1, total, base=0, span=100)
