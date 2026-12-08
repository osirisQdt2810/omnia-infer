"""``SelectionService``: prepared choices -> fetch weights, serve, load (§2.6, D7).

Every choice must be offered and prepared in its mode — its resolved engine installed there
(``EngineService.env_state``, an install with another lock included: it still serves) — or the
request is refused at once with ``model_not_prepared``/``model_not_offered``; nothing changes
until every choice passes.
Resolving, fetching and validating all happen here, at request time; nothing about HOW a model
is served (its weights path, its engine's own environment, a device's options) does — that is
``WorkerPoolFactory``'s and ``ApplySelectionStep``'s own, at apply time (§2.6).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from omnia_infer.client.schemas.admin.selection import ModelChoice, Selection, SelectionUpdate
from omnia_infer.client.schemas.values import Mode
from omnia_infer.inference.catalog.offer import NoVariantForMode
from omnia_infer.server.services.failures import (
    ModelNotOffered,
    ModelNotPrepared,
    ModeUnsupported,
    UnknownModel,
)
from omnia_infer.server.services.jobs.apply_selection import ApplySelectionStep, ChosenEntry
from omnia_infer.server.services.jobs.fetch_weights import FetchWeightsStep
from omnia_infer.server.services.jobs.warm import WarmStep

if TYPE_CHECKING:
    from omnia_infer.core.home import HomeLayout, SelectionStore
    from omnia_infer.devices.machine import Environment
    from omnia_infer.inference.catalog import ModelCatalog
    from omnia_infer.inference.catalog.offer import ModelFilter, ModelOffer
    from omnia_infer.inference.install import ModelInstaller
    from omnia_infer.inference.install.state import ModelLibrary
    from omnia_infer.inference.serving import ConfigSwap, ModelManager
    from omnia_infer.server.services.admin.engines import EngineService
    from omnia_infer.server.services.jobs import Job, JobBoard
    from omnia_infer.server.services.pool_factory import WorkerPoolFactory


class SelectionService:
    def __init__(self, catalog: "ModelCatalog", model_offer: "ModelOffer",
                model_library: "ModelLibrary", home: "HomeLayout",
                model_manager: "ModelManager", config_swap: "ConfigSwap",
                selection_store: "SelectionStore", model_installer: "ModelInstaller",
                worker_pool_factory: "WorkerPoolFactory", job_board: "JobBoard", *,
                engine_service: "EngineService",
                model_filter: Optional["ModelFilter"] = None) -> None:
        self.catalog = catalog
        self.model_offer = model_offer
        self.model_library = model_library
        self.home = home
        self.model_manager = model_manager
        self.config_swap = config_swap
        self.selection_store = selection_store
        self.model_installer = model_installer
        self.worker_pool_factory = worker_pool_factory
        self.job_board = job_board
        self.engine_service = engine_service
        self.model_filter = model_filter

    def current(self) -> Selection:
        table = self.selection_store.read()
        return Selection(
            text=self._choice(table.get("text")),
            stt=tuple(self._choice(c) for c in table.get("stt", [])),
            tts=tuple(self._choice(c) for c in table.get("tts", [])),
            embeddings=self._choice(table.get("embeddings")),
            image=self._choice(table.get("image")))

    def _choice(self, raw) -> Optional[ModelChoice]:
        if not raw:
            return None
        return ModelChoice(raw["model"], raw["mode"], filtered=self._is_filtered(raw["model"]))

    def _is_filtered(self, model_id: str) -> bool:
        """Whether this already-selected model would no longer be offered: gone from the
        catalog entirely, or excluded by the server's own filter now (D8) — still served,
        never re-selectable once it is cleared."""
        if self.model_filter is None:
            return False
        try:
            spec = self.catalog.get(model_id)
        except KeyError:
            return True
        return not any(self.model_filter.offered(spec, mode) for mode in Mode)

    def update(self, update: SelectionUpdate, env: "Environment") -> "Job":
        """Raises :class:`~omnia_infer.server.services.failures.ModelNotOffered`/``ModelNotPrepared``/
        ``ModeUnsupported`` at once, before anything changes."""
        choices: dict[str, list[ChosenEntry]] = {}
        fetch_steps: list[FetchWeightsStep] = []

        def handle_single(kind: str, choice: Optional[ModelChoice]) -> None:
            if choice is None:
                return
            choices[kind] = [self._validate(kind, choice, env, fetch_steps)]

        def handle_list(kind: str, given: Optional[tuple]) -> None:
            if given is None:
                return
            choices[kind] = [self._validate(kind, c, env, fetch_steps) for c in given]

        handle_single("text", update.text)
        handle_list("stt", update.stt)
        handle_list("tts", update.tts)
        handle_single("embeddings", update.embeddings)
        handle_single("image", update.image)

        steps = [*fetch_steps, ApplySelectionStep(self.selection_store, self.worker_pool_factory,
                                                  self.model_manager, self.config_swap, choices)]
        if update.load:
            model_ids = [spec.id for entries in choices.values() for spec, _mode, _v in entries]
            steps.append(WarmStep(self.model_manager, model_ids))
        return self.job_board.submit("selection", "", steps,
                                     affected_kinds=frozenset(choices))

    def _validate(self, kind: str, choice: ModelChoice, env: "Environment",
                 fetch_steps: list) -> ChosenEntry:
        try:
            spec = self.catalog.get(choice.model)
        except KeyError:
            raise UnknownModel(f"{choice.model!r} is not a model this server has ever heard "
                              "of", model=choice.model) from None
        mode = Mode(choice.mode)
        if self.model_filter is not None and not self.model_filter.offered(spec, mode):
            raise ModelNotOffered(f"{choice.model!r} is not offered on this server",
                                 model=choice.model, mode=choice.mode,
                                 filter=self.model_filter.raw)
        try:
            variant = self.model_offer.resolve(spec, mode, env)
        except NoVariantForMode as exc:
            raise ModeUnsupported(str(exc), reason_code="no_build", model=exc.model_id,
                                 mode=exc.mode) from exc
        if self.engine_service.env_state(variant.engine, mode, env) == "not_prepared":
            raise ModelNotPrepared(f"{choice.model!r} is not prepared for {choice.mode}",
                                  model=choice.model, mode=choice.mode)
        # Always scheduled, files already there or not: the step verifies their sha256 once
        # and downloads only what is missing or corrupt.
        dest = self.home.model_dir(kind, spec.id)
        fetch_steps.append(FetchWeightsStep(spec.id, choice.mode, variant, dest,
                                            self.model_installer, self.model_library))
        return spec, mode, variant
