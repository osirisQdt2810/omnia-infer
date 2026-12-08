"""``FetchWeightsStep``: a model's pinned assets. Runs ONLY inside a selection job (§2.6, D7): it
never touches an engine's environment.

It always goes through the installer, even when the files look present (right size): that is
where each one's sha256 is verified once — a match downloads nothing, a size-matched corrupt file
is fetched again. The cheap size-only check (``ModelLibrary.is_present``) is for listings."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from omnia_infer.server.services.jobs.board import JobStep

if TYPE_CHECKING:
    from pathlib import Path

    from omnia_infer.inference.catalog.models import ModelVariant
    from omnia_infer.inference.install.model import ModelInstaller
    from omnia_infer.inference.install.state.models import ModelLibrary
    from omnia_infer.server.services.jobs.board import CancelToken, MonotonicProgress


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
        from omnia_infer.inference.install.fetch.pinned import FetchCancelled

        def fetch() -> None:
            self.installer.fetch(
                self.variant, self.mode, self.dest_dir,
                progress=lambda done, total: progress.weighted(done, total, base=0, span=100),
                cancelled=lambda: cancel.cancelled)

        try:
            await asyncio.to_thread(fetch)
        except FetchCancelled:
            # The .part file is kept for the next attempt to resume from; JobRunner's own
            # cancel check (before the next step, or after the last one) marks the job
            # "cancelled" — this is not a failure to report.
            return
        weights_mib = round(sum(a.size for a in self.variant.assets) / 1_000_000)
        self.library.mark_weights(self.model_id, present=True, weights_mib=weights_mib,
                                  weights_dir=self.dest_dir)
