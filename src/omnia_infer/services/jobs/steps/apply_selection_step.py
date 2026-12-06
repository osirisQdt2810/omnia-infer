"""``ApplySelectionStep``: write the new selection to ``config.toml``, then swap it into the
running :class:`~omnia_infer.serving.ModelManager` (0.5's ``Gateway.reconfigure``)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

from omnia_infer.services.jobs.steps.job_step import JobStep

if TYPE_CHECKING:
    from omnia_infer.home.selection_store import SelectionStore
    from omnia_infer.services.admin.selection_service import PendingRegistration
    from omnia_infer.services.jobs.job import CancelToken
    from omnia_infer.services.jobs.monotonic_progress import MonotonicProgress
    from omnia_infer.serving import ConfigSwap, ModelManager


class ApplySelectionStep(JobStep):
    def __init__(self, selection_store: "SelectionStore", selection_table: dict,
                model_manager: "ModelManager", config_swap: "ConfigSwap",
                registrations: Sequence["PendingRegistration"],
                replaced_model_ids: Sequence[str]) -> None:
        self.selection_store = selection_store
        self.selection_table = selection_table
        self.model_manager = model_manager
        self.config_swap = config_swap
        self.registrations = registrations
        self.replaced_model_ids = replaced_model_ids

    async def run(self, progress: "MonotonicProgress", cancel: "CancelToken") -> None:
        async def apply() -> None:
            self.selection_store.write(self.selection_table)
            for model_id in self.replaced_model_ids:
                pool = self.model_manager.unregister(model_id)
                if pool is not None:
                    await pool.stop_all("replaced by a new selection")
            for registration in self.registrations:
                self.model_manager.register(registration.model_id, registration.kind,
                                            registration.pool, registration.probe_name,
                                            registration.on_gpu)

        await self.config_swap.swap(apply)
        progress.set(100.0)
