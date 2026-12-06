"""``FetchWeightsStep``: a model's pinned assets. Runs ONLY inside a selection job (§2.6, D7): it
never touches an engine's environment."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from omnia_infer.services.jobs.steps.job_step import JobStep

if TYPE_CHECKING:
    from pathlib import Path

    from omnia_infer.catalog.model_variant import ModelVariant
    from omnia_infer.install.model_installer import ModelInstaller
    from omnia_infer.install.model_library import ModelLibrary
    from omnia_infer.services.jobs.job import CancelToken
    from omnia_infer.services.jobs.monotonic_progress import MonotonicProgress


class FetchWeightsStep(JobStep):
    def __init__(self, model_id: str, mode: str, variant: "ModelVariant", dest_dir: "Path",
                installer: "ModelInstaller", library: "ModelLibrary") -> None:
        self.model_id = model_id
        self.mode = mode
        self.variant = variant
        self.dest_dir = dest_dir
        self.installer = installer
        self.library = library

    async def run(self, progress: "MonotonicProgress", cancel: "CancelToken") -> None:
        if self.library.entry(self.model_id).weights_present:
            progress.set(100.0)
            return

        def fetch() -> None:
            self.installer.fetch(
                self.variant, self.mode, self.dest_dir,
                progress=lambda done, total: progress.weighted(done, total, base=0, span=100))

        await asyncio.to_thread(fetch)
        weights_mib = round(sum(a.size for a in self.variant.assets) / 1_000_000)
        self.library.mark_weights(self.model_id, present=True, weights_mib=weights_mib)
