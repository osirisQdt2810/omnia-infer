"""``SelectionService``: prepared choices -> fetch weights, serve, load (§2.6, D7).

Every choice must be offered and prepared in its mode, or the request is refused at once with
``model_not_prepared``/``model_not_offered`` — nothing changes until every choice passes.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Optional

from omnia_infer_client.schemas.admin.selection import ModelChoice, Selection, SelectionUpdate
from omnia_infer_client.schemas.common import Mode

from omnia_infer.engines import ENGINES
from omnia_infer.install.env.engine_env import EngineEnv
from omnia_infer.services.failures import ModelNotOffered, ModelNotPrepared
from omnia_infer.services.jobs.steps.apply_selection_step import ApplySelectionStep
from omnia_infer.services.jobs.steps.fetch_weights_step import FetchWeightsStep
from omnia_infer.services.jobs.steps.warm_step import WarmStep
from omnia_infer.serving.worker_pool import WorkerPool

if TYPE_CHECKING:
    from omnia_infer.catalog import ModelCatalog
    from omnia_infer.catalog.offer import BackendResolver, ModelFilter
    from omnia_infer.environment import Environment
    from omnia_infer.home import HomeLayout, SelectionStore
    from omnia_infer.install import ModelInstaller, ModelLibrary
    from omnia_infer.services.jobs import Job, JobBoard
    from omnia_infer.serving import ConfigSwap, ModelManager


@dataclasses.dataclass(frozen=True)
class PendingRegistration:
    model_id: str
    kind: str
    pool: WorkerPool
    probe_name: str
    on_gpu: bool


class SelectionService:
    def __init__(self, catalog: "ModelCatalog", backend_resolver: "BackendResolver",
                model_library: "ModelLibrary", home: "HomeLayout",
                model_manager: "ModelManager", config_swap: "ConfigSwap",
                selection_store: "SelectionStore", model_installer: "ModelInstaller",
                job_board: "JobBoard", *, cpu_probe_name: str = "cpu",
                gpu_probe_name: str = "nvidia",
                model_filter: Optional["ModelFilter"] = None) -> None:
        self.catalog = catalog
        self.backend_resolver = backend_resolver
        self.model_library = model_library
        self.home = home
        self.model_manager = model_manager
        self.config_swap = config_swap
        self.selection_store = selection_store
        self.model_installer = model_installer
        self.job_board = job_board
        self.cpu_probe_name = cpu_probe_name
        self.gpu_probe_name = gpu_probe_name
        self.model_filter = model_filter

    def current(self) -> Selection:
        table = self.selection_store.read()
        return Selection(
            text=self._choice(table.get("text")),
            stt=tuple(self._choice(c) for c in table.get("stt", [])),
            tts=tuple(self._choice(c) for c in table.get("tts", [])),
            embeddings=self._choice(table.get("embeddings")),
            image=self._choice(table.get("image")))

    @staticmethod
    def _choice(raw) -> Optional[ModelChoice]:
        return ModelChoice(raw["model"], raw["mode"]) if raw else None

    def update(self, update: SelectionUpdate, env: "Environment") -> "Job":
        """Raises :class:`~omnia_infer.services.failures.ModelNotOffered`/``ModelNotPrepared``
        before anything changes."""
        table = dict(self.selection_store.read())
        registrations: list[PendingRegistration] = []
        fetch_steps: list[FetchWeightsStep] = []
        replaced: list[str] = []

        def handle_single(kind: str, choice: Optional[ModelChoice]) -> None:
            if choice is None:
                return
            replaced.extend(self.model_manager.model_ids_of(kind))
            registrations.append(self._register_one(kind, choice, env, fetch_steps))
            table[kind] = {"model": choice.model, "mode": choice.mode}

        def handle_list(kind: str, choices: Optional[tuple]) -> None:
            if choices is None:
                return
            replaced.extend(self.model_manager.model_ids_of(kind))
            for choice in choices:
                registrations.append(self._register_one(kind, choice, env, fetch_steps))
            table[kind] = [{"model": c.model, "mode": c.mode} for c in choices]

        handle_single("text", update.text)
        handle_list("stt", update.stt)
        handle_list("tts", update.tts)
        handle_single("embeddings", update.embeddings)
        handle_single("image", update.image)

        steps = [*fetch_steps, ApplySelectionStep(self.selection_store, table,
                                                  self.model_manager, self.config_swap,
                                                  registrations, replaced)]
        if update.load:
            steps.append(WarmStep(self.model_manager, [r.model_id for r in registrations]))
        return self.job_board.submit("selection", "", steps)

    def _register_one(self, kind: str, choice: ModelChoice, env: "Environment",
                      fetch_steps: list) -> PendingRegistration:
        spec = self.catalog.get(choice.model)
        mode = Mode(choice.mode)
        if self.model_filter is not None and not self.model_filter.offered(spec, mode):
            raise ModelNotOffered(f"{choice.model!r} is not offered on this server",
                                 model=choice.model, mode=choice.mode,
                                 filter=self.model_filter.raw)
        entry = self.model_library.entry(spec.id)
        if choice.mode not in entry.prepared_modes:
            raise ModelNotPrepared(f"{choice.model!r} is not prepared for {choice.mode}",
                                  model=choice.model, mode=choice.mode)
        variant = self.backend_resolver.variant(spec, mode, env)
        if variant is None:
            raise ModelNotPrepared(f"{choice.model!r} has no engine for {choice.mode} here",
                                  model=choice.model, mode=choice.mode)
        if not entry.weights_present:
            dest = self.home.model_dir(kind, spec.id)
            fetch_steps.append(FetchWeightsStep(spec.id, choice.mode, variant, dest,
                                                self.model_installer, self.model_library))
        engine = ENGINES.get(variant.engine)()
        probe_name = self.cpu_probe_name if mode is Mode.CPU else self.gpu_probe_name
        library_dirs = self._library_dirs(engine, mode, env)
        served_model = self._served_model(spec, mode, variant)

        def launch_factory(port, device):
            env_obj = EngineEnv(self.home.engine_dir(variant.engine) / "env",
                               self.home.model_cache, library_dirs)
            return engine.launch(served_model, device, env_obj, port)

        pool = WorkerPool(spec.id, variant.needs(mode).needs_mib if mode is Mode.GPU else 0,
                          self.home.logs_dir, launch_factory=launch_factory,
                          max_concurrency=engine.max_concurrency)
        return PendingRegistration(spec.id, kind, pool, probe_name, mode is Mode.GPU)

    @staticmethod
    def _library_dirs(engine, mode, env) -> tuple[str, ...]:
        from omnia_infer.engines.requirements import GpuLibsRequirement

        plan = engine.requirements(mode, env)
        return tuple(str(step.version) for step in plan.steps
                    if isinstance(step, GpuLibsRequirement))

    @staticmethod
    def _served_model(spec, mode, variant):
        from omnia_infer.config.sections.served_model import ServedModel

        return ServedModel(id=spec.id, kind=spec.kind.value, mode=mode.value,
                          required_mib=variant.needs(mode).needs_mib, ctx_size=variant.ctx_size,
                          server_args=variant.server_args, options={"model": spec.id})
