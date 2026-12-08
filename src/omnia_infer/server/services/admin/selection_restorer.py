"""``SelectionRestorer``: register every served model again after a restart — a fresh
``ModelManager`` otherwise serves nothing until the next ``PUT /admin/selection`` (§2.6).

Hand-config ``[[models]]`` (vLLM/SDXL, unchanged since 0.5) register first, each on its own
engine, through :meth:`~omnia_infer.server.services.pool_factory.WorkerPoolFactory.build_hand`; the
catalog's own ``[selection]`` follows, through the SAME
:meth:`~omnia_infer.server.services.pool_factory.WorkerPoolFactory.build` a pick uses — so a model
served right after a pick and one re-served after a restart cannot drift apart. Each selected
model's library record is refreshed from disk first, so weights that moved with ``--models-dir``
are served rather than reported not ready.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from omnia_infer.core.home import HomeLayout
    from omnia_infer.devices.machine import Environment
    from omnia_infer.inference.catalog import ModelCatalog
    from omnia_infer.inference.catalog.offer import ModelOffer
    from omnia_infer.inference.install.state import ModelLibrary
    from omnia_infer.inference.serving import ModelManager
    from omnia_infer.server.services.admin.selection import SelectionService
    from omnia_infer.server.services.pool_factory import WorkerPoolFactory

_LOG = logging.getLogger(__name__)


class SelectionRestorer:
    def __init__(self, catalog: "ModelCatalog", model_offer: "ModelOffer",
                selection_service: "SelectionService", model_manager: "ModelManager",
                worker_pool_factory: "WorkerPoolFactory", home: "HomeLayout",
                model_library: "ModelLibrary") -> None:
        self.catalog = catalog
        self.model_offer = model_offer
        self.selection_service = selection_service
        self.model_manager = model_manager
        self.worker_pool_factory = worker_pool_factory
        self.home = home
        self.model_library = model_library

    def restore(self, environment: "Environment") -> None:
        """``environment`` is taken fresh every call (never stored): a home's own
        ``operator_binaries`` may change at ``refresh_environment()`` time, after this restorer was built."""
        hand_ids = {spec.id for spec in self._hand_config_models() if self._register_hand(spec)}
        for kind, choice in self._selected_choices():
            if choice.model in hand_ids:
                _LOG.warning("restore: %r is both a hand [[models]] entry and this "
                            "selection's own choice; the selection wins", choice.model)
            self._register_selected(kind, choice, environment)

    def _hand_config_models(self) -> list:
        """A hand-written ``[[models]]`` list from this home's own ``config.toml`` — vLLM/SDXL,
        unchanged since 0.5: its own ``engine`` and ``[models.options]`` are read as-is, never
        resolved through the catalog. Empty where there is none (a config.toml with
        ``[selection]`` only, the common case)."""
        try:  # stdlib from 3.11
            import tomllib
        except ModuleNotFoundError:  # pragma: no cover - depends on the interpreter
            import tomli as tomllib  # type: ignore[no-redef]

        from omnia_infer.core.errors import ConfigError
        from omnia_infer.core.home.hand_models import SectionReader

        try:
            data = tomllib.loads(self.home.config_file.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            return []
        reader = SectionReader()
        specs = []
        for index, entry in enumerate(data.get("models", [])):
            try:
                specs.append(reader.model(entry, index))
            except ConfigError as exc:
                _LOG.warning("restore: skipping a hand [[models]] entry: %s", exc)
        return specs

    def _register_hand(self, spec) -> bool:
        """Whether ``spec`` actually got registered (an unknown engine never does) — so
        :meth:`restore` knows which ids a selection choice sharing one is really replacing."""
        try:
            registration = self.worker_pool_factory.build_hand(spec)
        except KeyError:
            _LOG.warning("restore: %r names an unknown engine %r; not served", spec.id,
                        spec.engine)
            return False
        self.model_manager.register(registration.model_id, registration.kind, registration.pool,
                                    registration.probe_name, registration.on_gpu,
                                    registration.engine_name)
        return True

    def _selected_choices(self) -> list:
        selection = self.selection_service.current()
        out = []
        if selection.text is not None:
            out.append(("text", selection.text))
        if selection.embeddings is not None:
            out.append(("embeddings", selection.embeddings))
        if selection.image is not None:
            out.append(("image", selection.image))
        out += [("stt", c) for c in selection.stt]
        out += [("tts", c) for c in selection.tts]
        return out

    def _register_selected(self, kind: str, choice, environment: "Environment") -> None:
        from omnia_infer.client.schemas.values import Mode

        try:
            spec = self.catalog.get(choice.model)
        except KeyError:
            _LOG.warning("restore: %r is not a model this server knows any more; not served",
                        choice.model)
            return
        mode = Mode(choice.mode)
        variant = self.model_offer.try_resolve(spec, mode, environment)
        if variant is None:
            _LOG.warning("restore: %r has no engine for %s here; not served", spec.id,
                        choice.mode)
            return
        # The record may still name the folder they were fetched into before a --models-dir
        # move; InferenceService's readiness check reads that record, so bring it to the disk.
        self.model_library.is_present(spec.id, variant, self.home.model_dir(kind, spec.id))
        registration = self.worker_pool_factory.build(spec, mode, variant)
        self.model_manager.register(registration.model_id, kind, registration.pool,
                                    registration.probe_name, registration.on_gpu,
                                    registration.engine_name)
