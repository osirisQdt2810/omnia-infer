"""``ModelLibraryService``: every catalog model × mode with its availability, env and weights
state and disk use; ``prepare``/``remove`` each return a :class:`~omnia_infer.services.jobs.
job.Job` (§2.6, §2.8)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Sequence

from omnia_infer_client.schemas.admin.library import (
    BackendInfo,
    DiskUsage,
    LibraryListing,
    LibraryModel,
    ModelModeState,
)
from omnia_infer_client.schemas.common import Mode

from omnia_infer.catalog.offer import Availability
from omnia_infer.engines import ENGINES
from omnia_infer.install.disk_space import DiskSpace
from omnia_infer.services.failures import ModelNotOffered, ModeUnsupported
from omnia_infer.services.jobs.steps.ensure_engine_step import EnsureEngineStep, lock_fingerprint
from omnia_infer.services.jobs.steps.fetch_weights_step import FetchWeightsStep
from omnia_infer.services.jobs.steps.remove_model_step import RemoveModelStep

if TYPE_CHECKING:
    from omnia_infer.catalog import ModelCatalog
    from omnia_infer.catalog.offer import AvailabilityResolver, BackendResolver, ModelFilter
    from omnia_infer.environment import Environment
    from omnia_infer.home import HomeLayout
    from omnia_infer.install import EngineInstaller, InstallRecord, ModelInstaller, ModelLibrary
    from omnia_infer.services.admin.engine_service import EngineService
    from omnia_infer.services.jobs import Job, JobBoard
    from omnia_infer.serving import ModelManager


class ModelLibraryService:
    def __init__(self, catalog: "ModelCatalog", backend_resolver: "BackendResolver",
                availability: "AvailabilityResolver", install_record: "InstallRecord",
                model_library: "ModelLibrary", home: "HomeLayout",
                engine_installer: "EngineInstaller", job_board: "JobBoard",
                engine_service: "EngineService", model_manager: "ModelManager",
                server_version: str, model_filter: Optional["ModelFilter"] = None, *,
                model_installer: Optional["ModelInstaller"] = None) -> None:
        self.catalog = catalog
        self.backend_resolver = backend_resolver
        self.availability = availability
        self.install_record = install_record
        self.model_library = model_library
        self.home = home
        self.engine_installer = engine_installer
        self.job_board = job_board
        self.engine_service = engine_service
        self.model_manager = model_manager
        self.model_installer = model_installer
        self.server_version = server_version
        self.model_filter = model_filter

    def list(self, env: "Environment", *, kind: str = "", mode: str = "",
            prepared: Optional[bool] = None, show_all: bool = False,
            diagnostics: bool = False) -> LibraryListing:
        models = []
        for spec in self.catalog.models():
            if kind and spec.kind.value != kind:
                continue
            modes_out = self._modes_for(spec, env, mode, prepared, diagnostics, show_all)
            if not modes_out:
                continue
            voices = tuple(v.id for v in spec.voices)
            size_mib = round(sum(a.size for v in spec.variants for a in v.assets) / 1_000_000)
            models.append(LibraryModel(id=spec.id, kind=spec.kind.value, name=spec.name,
                                       licence=spec.licence, size_mib=size_mib,
                                       modes=modes_out, language=spec.language, voices=voices))
        disk = DiskUsage(weights_mib=self._weights_mib(), envs_mib=self._envs_mib(),
                         free_mib=round(DiskSpace().free(self.home.root) / 1_000_000))
        return LibraryListing(models=tuple(models), disk=disk,
                              model_filter=self.model_filter.raw if self.model_filter else "")

    def model(self, model_id: str, env: "Environment", *, diagnostics: bool = False
             ) -> LibraryModel:
        listing = self.list(env, show_all=True, diagnostics=diagnostics)
        for model in listing.models:
            if model.id == model_id:
                return model
        raise KeyError(model_id)

    def _modes_for(self, spec, env, mode_filter, prepared, diagnostics, show_all):
        modes_out: dict = {}
        for m in (Mode.CPU, Mode.GPU):
            if mode_filter and m.value != mode_filter:
                continue
            result = self.availability.resolve(spec, m, env)
            if result.availability == Availability.NO_BUILD and not show_all:
                continue
            if result.availability == Availability.FILTERED and not diagnostics:
                continue
            variant = self.backend_resolver.variant(spec, m, env)
            env_state, env_mib, backend = "not_prepared", 0, None
            weights, weights_mib = "absent", 0
            if variant is not None:
                plan = ENGINES.get(variant.engine)().requirements(m, env)
                env_mib = plan.total_mib
                entry = self.model_library.entry(spec.id)
                if m.value in entry.prepared_modes:
                    fingerprint = lock_fingerprint(plan)
                    installed = self.install_record.is_installed(variant.engine, m.value,
                                                                  fingerprint)
                    env_state = "prepared" if installed else "update_available"
                weights = "present" if entry.weights_present else "absent"
                weights_mib = round(sum(a.size for a in variant.assets) / 1_000_000)
                if diagnostics:
                    backend = BackendInfo(variant.engine)
            if prepared is not None and (env_state == "prepared") != prepared:
                continue
            modes_out[m.value] = ModelModeState(
                availability=result.availability.value, reason_code=result.reason_code,
                reason=result.reason, viable=result.viable, needs_mib=result.needs_mib,
                env=env_state, env_mib=env_mib, weights=weights, weights_mib=weights_mib,
                backend=backend)
        return modes_out

    def _weights_mib(self) -> int:
        return sum(entry.weights_mib for entry in self.model_library.read().values())

    def _envs_mib(self) -> int:
        return 0  # a planning value (§2.6); real disk use needs walking every engine's env

    def prepare(self, model_id: str, modes: Sequence[str], env: "Environment") -> "Job":
        """Raises :class:`~omnia_infer.services.failures.ModelNotOffered`/``ModeUnsupported``
        at once, before any job starts."""
        spec = self.catalog.get(model_id)
        steps = []
        for mode_str in modes:
            mode = Mode(mode_str)
            if self.model_filter is not None and not self.model_filter.offered(spec, mode):
                raise ModelNotOffered(f"{model_id!r} is not offered on this server",
                                     model=model_id, mode=mode_str,
                                     filter=self.model_filter.raw)
            variant = self.backend_resolver.variant(spec, mode, env)
            if variant is None:
                raise ModeUnsupported(f"{model_id!r} has no build for {mode_str} here",
                                     reason_code="no_build", model=model_id, mode=mode_str)

            def mark(model_id=model_id, mode_str=mode_str, engine=variant.engine) -> None:
                self.model_library.mark_prepared(model_id, mode_str, engine)

            steps.append(EnsureEngineStep(variant.engine, mode_str, env, self.engine_installer,
                                          self.install_record, self.server_version,
                                          on_success=mark))
        return self.job_board.submit("prepare", model_id, steps)

    def fetch(self, model_id: str, mode: str, env: "Environment") -> "Job":
        """Weights ahead of a pick (D7's own ``fetch``, never an environment): raises
        :class:`~omnia_infer.services.failures.ModelNotOffered`/``ModeUnsupported`` at once,
        before any download starts."""
        assert self.model_installer is not None, "fetch() needs a ModelInstaller"
        spec = self.catalog.get(model_id)
        mode_enum = Mode(mode)
        if self.model_filter is not None and not self.model_filter.offered(spec, mode_enum):
            raise ModelNotOffered(f"{model_id!r} is not offered on this server", model=model_id,
                                 mode=mode, filter=self.model_filter.raw)
        variant = self.backend_resolver.variant(spec, mode_enum, env)
        if variant is None:
            raise ModeUnsupported(f"{model_id!r} has no build for {mode} here",
                                 reason_code="no_build", model=model_id, mode=mode)
        dest = self.home.model_dir(spec.kind.value, model_id)
        step = FetchWeightsStep(model_id, mode, variant, dest, self.model_installer,
                               self.model_library)
        return self.job_board.submit("fetch", model_id, [step])

    def remove(self, model_id: str, *, mode: Optional[str] = None, part: str = "all") -> "Job":
        step = RemoveModelStep(model_id, mode, part, self.model_manager, self.model_library,
                              self.engine_service, self.home.model_cache / model_id)
        return self.job_board.submit("remove", model_id, [step])
