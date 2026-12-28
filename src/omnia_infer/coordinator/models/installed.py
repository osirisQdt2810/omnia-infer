"""``InstalledModels``: which models a ``/v1`` request may name, in which mode, and the pool that
runs each — built and registered the first time a request needs it.

A catalog model is SUPPORTED in a mode when this server offers it there (its model filter, D8),
an engine serves it here in that mode, and that engine's env is prepared for it; it is
INSTALLED in a mode when the weights its engine loads there are on disk. Supported and installed
is usable: a request naming it loads it on demand. With other machines' agents (a cluster), what
a live node holds counts too: its prepared engine, its weights; such a model is placed only on
the nodes that hold both. There is no selection: every usable model is
served, and the serving layer loads and unloads them as requests come and go.

The mode is the request's own ``X-Omnia-Mode`` header when it names one. Without it: the mode
the model is loaded in now, else GPU when it is usable and viable there, else CPU, else GPU.

A hand-config ``[[models]]`` model (vLLM/SDXL, unchanged since 0.5) is registered as written at
start (:meth:`InstalledModels.register_hand_models`), in the one mode its probe gives it.

An operator's ``[context."<id>"]`` tables (and ``OMNIA_INFER_CTX_SIZE``) are checked at start
against every installed text model (:meth:`InstalledModels.check_context`), so a window a model
cannot run is a config error then, not a failed request later.

Holds: ``ModeInstall``, ``ClusterHoldings``, ``InstalledModels``.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import TYPE_CHECKING, Optional, Protocol

from omnia_infer.client.schemas.openai.models import ModelObject
from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.core.errors import BadRequest, ConfigError, NotConfigured
from omnia_infer.core.failures import (
    ModelNotInstalled,
    ModelNotOffered,
    ModelNotPrepared,
    UnknownModel,
)
from omnia_infer.core.home.tables.document import CTX_SIZE_ENV
from omnia_infer.engines.registry import ENGINES
from omnia_infer.library.catalog.retired import RETIRED

if TYPE_CHECKING:
    from omnia_infer.coordinator.admin.engines.service import EngineService
    from omnia_infer.coordinator.model_manager import ModelManager
    from omnia_infer.coordinator.models.pool_factory import ReplicaPoolFactory
    from omnia_infer.core.devices.compatibility.environment import Environment
    from omnia_infer.core.home import HomeLayout
    from omnia_infer.engines.launch import ServedModel
    from omnia_infer.library.catalog import ModelCatalog
    from omnia_infer.library.catalog.models import ModelSpec, ModelVariant
    from omnia_infer.library.catalog.offer import AvailabilityResolver, ModelFilter, ModelOffer
    from omnia_infer.library.install.state import ModelLibrary

_LOG = logging.getLogger(__name__)
#: An engine env this ready serves (an older lock still serves until it is updated).
_READY_ENVS = frozenset({"prepared", "update_available"})


@dataclasses.dataclass(frozen=True)
class ModeInstall:
    """One catalog model in one mode, here: offered, which variant serves it, its engine's env,
    and whether its weights are on disk."""

    offered: bool
    variant: Optional["ModelVariant"]
    #: ``EngineService.env_state``'s own: ``prepared`` | ``update_available`` | ``not_prepared``.
    env: str
    env_mib: int
    installed: bool

    @property
    def supported(self) -> bool:
        return self.offered and self.variant is not None and self.env in _READY_ENVS

    @property
    def usable(self) -> bool:
        return self.supported and self.installed


class ClusterHoldings(Protocol):
    """What the live nodes of a cluster hold installed (``RemoteAgent``)."""

    def holds(self, engine: str, mode: str, model: str) -> bool:
        """Whether one live node holds both the engine for the mode and the model's weights."""
        ...


class InstalledModels:
    def __init__(self, catalog: "ModelCatalog", model_offer: "ModelOffer",
                availability: "AvailabilityResolver", model_library: "ModelLibrary",
                home: "HomeLayout", engine_service: "EngineService",
                model_manager: "ModelManager", pool_factory: "ReplicaPoolFactory",
                environment: "Environment", model_filter: Optional["ModelFilter"] = None,
                cluster: Optional[ClusterHoldings] = None) -> None:
        """``cluster``: other machines' holdings, which count as this server's own (None: this
        machine only)."""
        self.catalog = catalog
        self.model_offer = model_offer
        self.availability = availability
        self.model_library = model_library
        self.home = home
        self.engine_service = engine_service
        self.model_manager = model_manager
        self.pool_factory = pool_factory
        #: Replaced by the Container when it reads the home's environment again.
        self.environment = environment
        self.model_filter = model_filter
        self.cluster = cluster
        #: Every hand-config model registered at start: id -> (kind, the one ref it runs as).
        self._hand: dict[str, tuple[str, ModelRef]] = {}
        #: Each hand-config model's context window (``ReplicaPoolFactory.hand_context_tokens``).
        self._hand_context: dict[str, int] = {}

    # --- what is usable --------------------------------------------------------------------------
    def state(self, spec: "ModelSpec", mode: Mode,
              environment: Optional["Environment"] = None) -> ModeInstall:
        """``spec`` in ``mode`` on this server (on ``environment``, this server's own for
        None), read now: the install record and the disk, and any live node's holdings."""
        environment = environment or self.environment
        offered = self.model_filter is None or self.model_filter.offered(spec, mode)
        variant = self.model_offer.try_resolve(spec, mode, environment)
        if variant is None:
            return ModeInstall(offered, None, "not_prepared", 0, False)
        plan = ENGINES.get(variant.engine)().requirements(mode, environment)
        env = self.engine_service.env_state(variant.engine, mode, environment, plan)
        installed = self.model_library.is_present(spec.id, variant,
                                                  self.home.model_dir(spec.kind.value, spec.id))
        local = env in _READY_ENVS and installed
        if not local and self.cluster is not None \
                and self.cluster.holds(variant.engine, mode.value, spec.id):
            env, installed = "prepared", True
        return ModeInstall(offered, variant, env, plan.total_mib, installed)

    def is_hand(self, model_id: str) -> bool:
        """Whether ``model_id`` is a hand ``[[models]]`` entry (one may shadow a catalog id)."""
        return model_id in self._hand

    def context_tokens(self, spec: "ModelSpec", mode: Mode,
                       variant: Optional["ModelVariant"]) -> int:
        """The tokens one request to ``spec`` in ``mode`` (served by ``variant``) may hold,
        prompt and output together; 0 for a kind with none, or with no variant here."""
        return self.pool_factory.context_tokens(spec, mode, variant) if variant else 0

    def served(self, spec: "ModelSpec", mode: Mode,
               variant: Optional["ModelVariant"]) -> Optional["ServedModel"]:
        """``spec`` in ``mode`` as a launch would run it now, its context settings laid over
        (``ReplicaPoolFactory.served``); None with no variant here, or settings it cannot run."""
        if variant is None:
            return None
        try:
            return self.pool_factory.served(spec, mode, variant)
        except ConfigError:
            return None

    def check_context(self) -> None:
        """Every ``[context."<id>"]`` names a catalog text model by its id, and every installed
        one can run with what its table and ``OMNIA_INFER_CTX_SIZE`` set.

        Raises:
            ConfigError: the first that cannot.
        """
        store, with_context = self.pool_factory.context_store, self._with_context()
        store.check()
        for model_id in store.model_ids():
            where = f'[context."{model_id}"]'
            try:
                spec = self.catalog.get(model_id)
            except KeyError:
                raise ConfigError(f"{where}: no pinned model has the id {model_id!r}") from None
            if spec.id != model_id:
                raise ConfigError(f"{where}: name it by its id, {spec.id!r}")
            if spec not in with_context:
                raise ConfigError(f"{where}: {model_id!r} is a {spec.kind.value} model; only a "
                                  "text model has a context")
        for spec in with_context:
            for mode in Mode:
                state = self.state(spec, mode)
                if state.variant is not None and state.installed:
                    self.pool_factory.served(spec, mode, state.variant)
        for warning in self.context_warnings():
            _LOG.warning("%s", warning)

    def _with_context(self) -> list["ModelSpec"]:
        """The catalog's models whose requests have a window (``Engine.has_context``)."""
        return [spec for spec in self.catalog.models()
                if any(ENGINES.get(variant.engine).has_context for variant in spec.variants)]

    def context_warnings(self) -> list[str]:
        """One line per installed text model and engine whose context settings name a key that
        engine does not use (``TextEngine.unused_context``): the key is ignored, not refused, so a
        stale or another engine's setting never stops the gateway. Read afresh each call; a
        model whose settings cannot be read at all is left to :meth:`check_context`."""
        store = self.pool_factory.context_store
        try:
            tables = set(store.model_ids())
        except (ConfigError, ValueError):  # a config.toml that does not parse: check_context's
            return []
        warnings: list[str] = []
        for spec in self._with_context():
            try:
                settings = store.settings(spec.id)
            except ConfigError:
                continue
            if not settings:
                continue
            engines: set[str] = set()
            for mode in Mode:
                state = self.state(spec, mode)
                if state.variant is None or not state.installed:
                    continue
                engine = ENGINES.get(state.variant.engine)()
                unused = engine.unused_context(settings)
                if unused and state.variant.engine not in engines:
                    engines.add(state.variant.engine)
                    sources = {store.source(spec.id, key) for key in unused} - {""}
                    where = " and ".join(sorted(sources, key=lambda w: (w == CTX_SIZE_ENV, w))) or (
                        f'[context."{spec.id}"]' if spec.id in tables else CTX_SIZE_ENV)
                    warnings.append(f"{where}: {engine.label or state.variant.engine} does not "
                                    f"use {', '.join(unused)} (set for another engine); ignored")
        return warnings

    # --- one request's model and mode -------------------------------------------------------------
    def resolve(self, kind: str, model_id: str, mode: Optional[Mode] = None) -> ModelRef:
        """The model and mode a request for ``kind`` (any kind for "") runs on: ``model_id`` (or,
        for "", the kind's first usable model, a loaded one first) in ``mode`` (or, for None,
        the mode policy above).

        Raises:
            UnknownModel: no pinned model has that id.
            BadRequest: it is a model of another kind.
            ModelNotOffered: this server's filter does not offer it (in ``mode``).
            ModelNotPrepared: its weights are installed but its engine's env is not prepared.
            ModelNotInstalled: it is not installed in ``mode`` (or in any mode it runs in here).
            NotConfigured: no model was named, and none of ``kind`` is installed.
        """
        if not model_id:
            return self._first(kind, mode)
        hand = self._hand.get(model_id)
        if hand is not None:
            hand_kind, ref = hand
            self._check_kind(model_id, hand_kind, kind)
            if mode is not None and mode is not ref.mode:
                raise ModelNotInstalled(f"{model_id!r} runs on the {ref.mode.value.upper()} "
                                        "only on this server", model=model_id, mode=mode.value)
            return ref
        try:
            spec = self.catalog.get(model_id)
        except KeyError:
            raise UnknownModel(RETIRED.get(model_id) or f"{model_id!r} is not a model this server "
                               "has ever heard of", model=model_id) from None
        self._check_kind(model_id, spec.kind.value, kind)
        if mode is not None:
            ref = ModelRef(spec.id, mode)
            if not self.model_manager.registered(ref):
                self._refuse_unless_usable(spec, mode, self.state(spec, mode))
            return ref
        loaded = self.model_manager.loaded_modes(spec.id)
        if loaded:
            return ModelRef(spec.id, Mode(loaded[0]))
        states = {m: self.state(spec, m) for m in Mode}
        chosen = self._default_mode(spec, states)
        if chosen is None:
            self._refuse(spec, states)
        return ModelRef(spec.id, chosen)

    def _default_mode(self, spec: "ModelSpec", states: dict) -> Optional[Mode]:
        gpu, cpu = states[Mode.GPU], states[Mode.CPU]
        if gpu.usable and self.availability.resolve(spec, Mode.GPU, self.environment).viable:
            return Mode.GPU
        if cpu.usable:
            return Mode.CPU
        return Mode.GPU if gpu.usable else None

    def _refuse_unless_usable(self, spec: "ModelSpec", mode: Mode, state: ModeInstall) -> None:
        if state.usable:
            return
        if not state.offered:
            raise ModelNotOffered(f"{spec.id!r} is not offered on this server for {mode.value}",
                                  model=spec.id, mode=mode.value,
                                  filter=self.model_filter.raw if self.model_filter else "")
        if state.installed:
            raise ModelNotPrepared(f"{spec.id!r} is installed, but this server is not prepared "
                                   f"to run it on the {mode.value.upper()}", model=spec.id,
                                   mode=mode.value)
        raise ModelNotInstalled(f"{spec.id!r} is not installed for the {mode.value.upper()} on "
                                "this server", model=spec.id, mode=mode.value)

    def _refuse(self, spec: "ModelSpec", states: dict) -> None:
        """Say why ``spec`` runs in no mode here: the most telling reason of its modes'."""
        if not any(state.offered for state in states.values()):
            self._refuse_unless_usable(spec, Mode.CPU, states[Mode.CPU])
        for mode, state in states.items():
            if state.offered and state.installed:
                self._refuse_unless_usable(spec, mode, state)
        raise ModelNotInstalled(f"{spec.id!r} is not installed on this server", model=spec.id,
                                mode="")

    @staticmethod
    def _check_kind(model_id: str, its_kind: str, kind: str) -> None:
        if kind and its_kind != kind:
            raise BadRequest(f"{model_id!r} is a {its_kind} model, not a {kind} one")

    def _first(self, kind: str, mode: Optional[Mode]) -> ModelRef:
        hand = [ref for hand_kind, ref in self._hand.values()
                if hand_kind == kind and (mode is None or ref.mode is mode)]
        specs = [s for s in self.catalog.models()
                 if s.kind.value == kind and s.id not in self._hand]
        for ref in hand:
            if ref.mode.value in self.model_manager.loaded_modes(ref.id):
                return ref
        for spec in specs:
            loaded = [m for m in self.model_manager.loaded_modes(spec.id)
                      if mode is None or m == mode.value]
            if loaded:
                return ModelRef(spec.id, Mode(loaded[0]))
        if hand:
            return hand[0]
        for spec in specs:
            if mode is not None:
                if self.state(spec, mode).usable:
                    return ModelRef(spec.id, mode)
                continue
            chosen = self._default_mode(spec, {m: self.state(spec, m) for m in Mode})
            if chosen is not None:
                return ModelRef(spec.id, chosen)
        raise NotConfigured(f"no {kind} model is installed on this server yet; an admin can "
                            "download one (POST /admin/models/{id}/fetch)")

    # --- the pools --------------------------------------------------------------------------------
    def ensure(self, ref: ModelRef) -> None:
        """Register ``ref``'s pool (built once; its replica starts when a request needs it).

        Raises:
            KeyError: ``ref`` names no pinned model and no hand-config one.
            NotConfigured: its options or context settings cannot be run.
        """
        if self.model_manager.registered(ref):
            return
        spec = self.catalog.get(ref.id)
        variant = self.model_offer.resolve(spec, ref.mode, self.environment)
        try:
            registration = self.pool_factory.build(spec, ref.mode, variant)
        except ConfigError as exc:
            raise NotConfigured(f"{ref.id!r} cannot run as this server's config.toml sets it: "
                                f"{exc}", model=ref.id, mode=ref.mode.value) from None
        self.model_manager.register(registration.ref, registration.kind, registration.pool,
                                    registration.probe_name, registration.engine_name)

    def register_hand_models(self) -> None:
        """Every hand-written ``[[models]]`` entry of this home's ``config.toml``, registered as
        written; an entry naming an unknown engine is skipped with a warning. A
        ``[context."<id>"]`` for an id a hand entry takes is warned about: the hand entry
        shadows the catalog model, so the table changes nothing."""
        for spec in self._hand_config_models():
            try:
                registration = self.pool_factory.build_hand(spec)
            except KeyError:
                _LOG.warning("%r names an unknown engine %r; not served", spec.id, spec.engine)
                continue
            self.model_manager.register(registration.ref, registration.kind, registration.pool,
                                        registration.probe_name, registration.engine_name)
            self._hand[spec.id] = (registration.kind, registration.ref)
            self._hand_context[spec.id] = self.pool_factory.hand_context_tokens(spec)
        for model_id in self.pool_factory.context_store.model_ids():
            if model_id in self._hand:
                _LOG.warning('[context."%s"] has no effect: a hand [[models]] entry serves %r '
                             "in place of the catalog model; set its context in that entry's "
                             "own options", model_id, model_id)

    def _hand_config_models(self) -> list:
        """The hand ``[[models]]`` list of this home's ``config.toml``; empty where there is
        none (the common case)."""
        try:  # stdlib from 3.11
            import tomllib
        except ModuleNotFoundError:  # pragma: no cover - depends on the interpreter
            import tomli as tomllib  # type: ignore[no-redef]

        from omnia_infer.core.home.tables.models.hand_written import SectionReader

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
                _LOG.warning("skipping a hand [[models]] entry: %s", exc)
        return specs

    # --- /v1/models -------------------------------------------------------------------------------
    def listing(self, kind: str = "") -> list[ModelObject]:
        """Every model a request may name now (of ``kind``, or every kind for ""), one per id:
        the modes it is usable in, those it is loaded in, and its context window (the largest
        of its usable modes')."""
        out = [ModelObject(model_id, hand_kind, (ref.mode.value,),
                           self.model_manager.loaded_modes(model_id),
                           context_tokens=self._hand_context.get(model_id, 0))
               for model_id, (hand_kind, ref) in self._hand.items()
               if not kind or hand_kind == kind]
        for spec in self.catalog.models():
            if (kind and spec.kind.value != kind) or spec.id in self._hand:
                continue
            usable = {m: s for m in Mode if (s := self.state(spec, m)).usable}
            if usable:
                context = max(self.context_tokens(spec, m, s.variant) for m, s in usable.items())
                out.append(ModelObject(spec.id, spec.kind.value, tuple(m.value for m in usable),
                                       self.model_manager.loaded_modes(spec.id),
                                       context_tokens=context,
                                       capabilities=spec.capabilities,
                                       stream_languages=spec.stream_languages))
        return out
