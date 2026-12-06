"""``ApplySelectionStep``: write the new selection to ``config.toml``, then swap it into the
running :class:`~omnia_infer.serving.ModelManager` (0.5's ``Gateway.reconfigure``).

Everything here runs at APPLY time — once the job board's single consumer actually starts this
step, never earlier — so the table it writes and the pools it replaces reflect what the
manager and the store ACTUALLY hold then, not a snapshot taken when the request first arrived
(two ``PUT``s racing, or one PUT and a ``prepare`` finishing mid-queue, must never leave a stale
choice written back, or two pools serving the same model).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Mapping, Sequence

from omnia_infer_client.schemas.common import Mode

from omnia_infer.services.jobs.steps.job_step import JobStep

if TYPE_CHECKING:
    from omnia_infer.bootstrap.worker_pool_factory import WorkerPoolFactory
    from omnia_infer.catalog.model_spec import ModelSpec
    from omnia_infer.catalog.model_variant import ModelVariant
    from omnia_infer.home.selection_store import SelectionStore
    from omnia_infer.services.jobs.job import CancelToken
    from omnia_infer.services.jobs.monotonic_progress import MonotonicProgress
    from omnia_infer.serving import ConfigSwap, ModelManager

#: One kind's chosen model(s): a single kind holds exactly one, a list kind (``stt``/``tts``)
#: zero or more.
ChosenEntry = tuple["ModelSpec", Mode, "ModelVariant"]
#: Only the kinds a ``SelectionUpdate`` actually named; a kind left out of this dict keeps
#: whatever the store already has for it.
_LIST_KINDS = frozenset({"stt", "tts"})


class ApplySelectionStep(JobStep):
    def __init__(self, selection_store: "SelectionStore", worker_pool_factory: "WorkerPoolFactory",
                model_manager: "ModelManager", config_swap: "ConfigSwap",
                choices: Mapping[str, Sequence[ChosenEntry]]) -> None:
        self.selection_store = selection_store
        self.worker_pool_factory = worker_pool_factory
        self.model_manager = model_manager
        self.config_swap = config_swap
        self.choices = choices

    async def run(self, progress: "MonotonicProgress", cancel: "CancelToken") -> None:
        async def apply() -> None:
            table = dict(self.selection_store.read())
            for kind, entries in self.choices.items():
                if kind in _LIST_KINDS:
                    # An explicit empty tuple (SelectionUpdate's own "clear every choice",
                    # never None, which SelectionService never puts in ``choices`` at all)
                    # writes right back as [].
                    table[kind] = [{"model": spec.id, "mode": mode.value}
                                  for spec, mode, _variant in entries]
                else:
                    # A single kind is only ever in ``choices`` with exactly one entry
                    # (SelectionService never records a None choice there).
                    spec, mode, _variant = entries[0]
                    table[kind] = {"model": spec.id, "mode": mode.value}
            self.selection_store.write(table)

            replaced = [model_id for kind in self.choices
                       for model_id in self.model_manager.model_ids_of(kind)]
            for model_id in replaced:
                pool = self.model_manager.unregister(model_id)
                if pool is not None:
                    await pool.stop_all("replaced by a new selection")
            for kind, entries in self.choices.items():
                for spec, mode, variant in entries:
                    registration = self.worker_pool_factory.build(spec, mode, variant)
                    self.model_manager.register(registration.model_id, kind, registration.pool,
                                                registration.probe_name, registration.on_gpu,
                                                registration.engine_name)

        await self.config_swap.swap(apply)
        progress.set(100.0)
