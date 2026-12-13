"""The model library: catalog × mode -> support, env, weights, disk and what runs; prepare,
fetch, remove.

    CatalogLookup        the catalog, its offer and availability, and the model filter
    EngineInstallation   the engine installer, install record, model installer and version
    ModelLibraryService  catalog x mode -> support/env/weights/disk/loaded; prepare/fetch/remove
                         -> Job

The first two are ``ModelLibraryService``'s own constructor collaborators, grouped so its
signature stays short.

An admin token's listing shows every model this server may offer here; any other token's shows
only what it can use — each model's modes that are installed and supported, no model left with
none (``can_manage`` false).
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Optional, Sequence

from omnia_infer.client.schemas.admin.library import (
    BackendInfo,
    DiskUsage,
    LibraryListing,
    LibraryModel,
    ModelModeState,
)
from omnia_infer.client.schemas.values import Kind, Mode, ModelRef
from omnia_infer.core.errors import BadRequest, NotFound
from omnia_infer.inference.catalog.offer import Availability, NoVariantForMode
from omnia_infer.inference.install.disk_space import DiskSpace
from omnia_infer.server.services.failures import (
    ModelNotOffered,
    ModelNotPrepared,
    ModeUnsupported,
)
from omnia_infer.server.services.jobs.ensure_engine import EnsureEngineStep
from omnia_infer.server.services.jobs.fetch_weights import FetchWeightsStep
from omnia_infer.server.services.jobs.remove_model import EnvRemoval, RemoveModelStep

if TYPE_CHECKING:
    from omnia_infer.core.home import HomeLayout
    from omnia_infer.devices.machine import Environment
    from omnia_infer.inference.catalog import ModelCatalog
    from omnia_infer.inference.catalog.offer import AvailabilityResolver, ModelFilter, ModelOffer
    from omnia_infer.inference.install import EngineInstaller, ModelInstaller
    from omnia_infer.inference.install.state import InstallRecord, ModelLibrary
    from omnia_infer.inference.serving import ModelManager
    from omnia_infer.server.services.admin.engines import EngineService
    from omnia_infer.server.services.installed_models import InstalledModels
    from omnia_infer.server.services.jobs import Job, JobBoard


@dataclasses.dataclass(frozen=True)
class CatalogLookup:
    """What a model is, whether it is offered, and how a ``(model, mode)`` resolves."""

    catalog: "ModelCatalog"
    model_offer: "ModelOffer"
    availability: "AvailabilityResolver"
    model_filter: Optional["ModelFilter"] = None


@dataclasses.dataclass(frozen=True)
class EngineInstallation:
    """What installs an engine's env (``prepare``) or a model's weights (``fetch``), and the
    version an install is recorded against."""

    engine_installer: "EngineInstaller"
    install_record: "InstallRecord"
    model_installer: "ModelInstaller"
    server_version: str


#: ``RemoveModelStep``'s own ``part`` values; anything else is a usage mistake, not "done".
_REMOVE_PARTS = frozenset({"all", "env", "weights"})


class ModelLibraryService:
    def __init__(self, catalog_lookup: CatalogLookup, engine_installation: EngineInstallation,
                model_library: "ModelLibrary", home: "HomeLayout", job_board: "JobBoard",
                engine_service: "EngineService", model_manager: "ModelManager",
                installed_models: "InstalledModels") -> None:
        self.catalog_lookup = catalog_lookup
        self.engine_installation = engine_installation
        self.model_library = model_library
        self.home = home
        self.job_board = job_board
        self.engine_service = engine_service
        self.model_manager = model_manager
        self.installed_models = installed_models

    def list(self, env: "Environment", *, kind: str = "", mode: str = "",
            prepared: Optional[bool] = None, show_all: bool = False,
            diagnostics: bool = False, admin: bool = True) -> LibraryListing:
        """The catalog as this server sees it. ``admin`` False (a use-only token): each model's
        installed and supported modes only, and no model left with none."""
        models = []
        for spec in self.catalog_lookup.catalog.models():
            if kind and spec.kind.value != kind:
                continue
            modes_out = self._modes_for(spec, env, mode, prepared, diagnostics and admin,
                                        show_all)
            if not admin:
                modes_out = {m: s for m, s in modes_out.items() if s.installed and s.supported}
            if not modes_out:
                continue
            voices = tuple(v.id for v in spec.voices)
            # The largest variant: one machine fetches one per mode, never the sum of them all.
            size_mib = round(max((sum(a.size for a in v.assets) for v in spec.variants),
                                 default=0) / 1_000_000)
            installed_mib = round(DiskSpace.used(
                self.home.model_dir(spec.kind.value, spec.id)) / 1_000_000)
            models.append(LibraryModel(id=spec.id, kind=spec.kind.value, name=spec.name,
                                       licence=spec.licence, size_mib=size_mib,
                                       modes=modes_out, language=spec.language, voices=voices,
                                       family=spec.family, size_label=spec.size_label,
                                       installed_mib=installed_mib))
        disk = DiskUsage(weights_mib=self._weights_mib(), envs_mib=self._envs_mib(),
                         free_mib=round(DiskSpace().free(self.home.root) / 1_000_000))
        return LibraryListing(models=tuple(models), disk=disk,
                              model_filter=self.catalog_lookup.model_filter.raw
                              if self.catalog_lookup.model_filter else "", can_manage=admin)

    def model(self, model_id: str, env: "Environment", *, diagnostics: bool = False,
              admin: bool = True) -> LibraryModel:
        listing = self.list(env, show_all=True, diagnostics=diagnostics, admin=admin)
        for model in listing.models:
            if model.id == model_id:
                return model
        raise KeyError(model_id)

    def _modes_for(self, spec, env, mode_filter, prepared, diagnostics, show_all):
        modes_out: dict = {}
        loaded = self.model_manager.loaded_modes(spec.id)
        for m in (Mode.CPU, Mode.GPU):
            if mode_filter and m.value != mode_filter:
                continue
            result = self.catalog_lookup.availability.resolve(spec, m, env)
            if result.availability == Availability.NO_BUILD and not show_all:
                continue
            if result.availability == Availability.FILTERED and not diagnostics:
                continue
            state = self.installed_models.state(spec, m, env)
            weights_mib = round(state.variant.size / 1_000_000) if state.variant else 0
            if prepared is not None and (state.env == "prepared") != prepared:
                continue
            device, offload = self.model_manager.seat_of(ModelRef(spec.id, m))
            context = self.installed_models.context_tokens(spec, m, state.variant)
            served = (self.installed_models.served(spec, m, state.variant)
                      if spec.kind is Kind.TEXT and context else None)
            modes_out[m.value] = ModelModeState(
                availability=result.availability.value, reason_code=result.reason_code,
                reason=result.reason, viable=result.viable, needs_mib=result.needs_mib,
                env=state.env, env_mib=state.env_mib, supported=state.supported,
                installed=state.installed,
                weights="present" if state.installed else "absent", weights_mib=weights_mib,
                loaded=m.value in loaded, device=device, offload=offload,
                context_tokens=context,
                ctx_size=(served.ctx_size or context) if served else 0,
                parallel=(served.parallel or 1) if served else 0,
                kv_cache_type=(served.kv_cache_type or "f16") if served else "",
                backend=BackendInfo(state.variant.engine) if diagnostics and state.variant
                else None)
        return modes_out

    def _weights_mib(self) -> int:
        return sum(entry.weights_mib for entry in self.model_library.read().values())

    def _envs_mib(self) -> int:
        """Real disk use, one ``du`` of every installed engine's own env (§2.6)."""
        total = 0
        for path in self.home.engines_dir.rglob("*"):
            if path.is_file():
                total += path.stat().st_size
        return round(total / 1_000_000)

    def prepare(self, model_id: str, modes: Sequence[str], env: "Environment") -> "Job":
        """Raises :class:`~omnia_infer.server.services.failures.ModelNotOffered`/``ModeUnsupported``
        at once, before any job starts."""
        spec = self._spec(model_id)
        steps = []
        for mode_str in modes:
            mode = self._mode(mode_str)
            if (self.catalog_lookup.model_filter is not None
                    and not self.catalog_lookup.model_filter.offered(spec, mode)):
                raise ModelNotOffered(f"{model_id!r} is not offered on this server",
                                     model=model_id, mode=mode_str,
                                     filter=self.catalog_lookup.model_filter.raw)
            variant = self._resolve(spec, mode, env)
            steps.append(EnsureEngineStep(
                variant.engine, mode_str, env, self.engine_installation.engine_installer,
                self.engine_installation.install_record, self.engine_installation.server_version))
        return self.job_board.submit("prepare", model_id, steps)

    def fetch(self, model_id: str, mode: str, env: "Environment") -> "Job":
        """Download ``model_id``'s weights for ``mode`` (D7's own ``fetch``, never an
        environment): once done, a request naming it in that mode loads it.

        Raises (at once, before any download starts):
            NotFound: no model has that id.
            ModelNotOffered: this server's filter does not offer it in ``mode``.
            ModeUnsupported: no engine serves it in ``mode`` here.
            ModelNotPrepared: its engine's env is not prepared for ``mode`` (prepare it first).
        """
        spec = self._spec(model_id)
        mode_enum = self._mode(mode)
        if (self.catalog_lookup.model_filter is not None
                and not self.catalog_lookup.model_filter.offered(spec, mode_enum)):
            raise ModelNotOffered(f"{model_id!r} is not offered on this server", model=model_id,
                                 mode=mode, filter=self.catalog_lookup.model_filter.raw)
        variant = self._resolve(spec, mode_enum, env)
        if self.engine_service.env_state(variant.engine, mode_enum, env) == "not_prepared":
            raise ModelNotPrepared(f"{model_id!r} is not prepared for {mode}: prepare it first "
                                   f"(POST /admin/models/{model_id}/prepare)", model=model_id,
                                   mode=mode)
        dest = self.home.model_dir(spec.kind.value, model_id)
        step = FetchWeightsStep(model_id, mode, variant, dest,
                               self.engine_installation.model_installer, self.model_library)
        return self.job_board.submit("fetch", model_id, [step])

    def remove(self, model_id: str, env: "Environment", *, mode: Optional[str] = None,
              part: str = "all") -> "Job":
        """``part``: ``"weights"`` (this model's own), ``"env"`` or ``"all"`` (both). An env is
        its ENGINE's for ``mode`` (every mode with None): removing it un-prepares every model
        on that engine there, not only ``model_id``."""
        if part not in _REMOVE_PARTS:
            raise BadRequest(f"part must be one of {sorted(_REMOVE_PARTS)}, not {part!r}")
        spec = self._spec(model_id)
        env_removals: tuple[EnvRemoval, ...] = ()
        if part in ("env", "all"):
            modes = (self._mode(mode),) if mode else (Mode.CPU, Mode.GPU)
            env_removals = tuple(self._env_removal(spec, m, env) for m in modes
                                 if self.catalog_lookup.model_offer.try_resolve(spec, m, env))
        step = RemoveModelStep(model_id, part, env_removals, self.model_manager,
                              self.model_library, self.engine_service,
                              self.home.model_dir(spec.kind.value, model_id))
        return self.job_board.submit("remove", model_id, [step])

    def _env_removal(self, spec, mode: Mode, env: "Environment") -> EnvRemoval:
        """``spec``'s engine env for ``mode``, and every catalog model sharing it there."""
        offer = self.catalog_lookup.model_offer
        engine = offer.try_resolve(spec, mode, env).engine
        sharing = tuple(other.id for other in self.catalog_lookup.catalog.models()
                        if (variant := offer.try_resolve(other, mode, env)) is not None
                        and variant.engine == engine)
        return EnvRemoval(engine, mode.value, sharing)

    def _spec(self, model_id: str):
        try:
            return self.catalog_lookup.catalog.get(model_id)
        except KeyError:
            raise NotFound(f"no model called {model_id!r}") from None

    def _resolve(self, spec, mode: Mode, env: "Environment"):
        try:
            return self.catalog_lookup.model_offer.resolve(spec, mode, env)
        except NoVariantForMode as exc:
            raise ModeUnsupported(str(exc), reason_code="no_build", model=exc.model_id,
                                 mode=exc.mode) from exc

    @staticmethod
    def _mode(mode_str: str) -> Mode:
        try:
            return Mode(mode_str)
        except ValueError:
            raise BadRequest(f"mode must be \"cpu\" or \"gpu\", not {mode_str!r}") from None
