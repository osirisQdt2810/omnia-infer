"""``ReplicaPoolFactory``: a resolved catalog model in a mode -> a
:class:`~omnia_infer.coordinator.ReplicaPool`, wired to launch for real — the weights path
``FetchWeightsStep`` actually wrote, the engine's own environment (its dedicated venv, or the
binary its build's archive holds, where ``EngineInstaller`` found it), an operator's own binary,
the CUDA libraries an ``EngineInstaller`` actually placed under ``<home>/bin/cuda/<version>``,
and the share of the weights placement keeps in system RAM; each launch carries its engine's
``gauges``, where the node agent reads the replica's load.

The ONE place this is done (§2.6, D7): ``InstalledModels`` builds every catalog model's pool
through :meth:`~ReplicaPoolFactory.build` the first time a request needs it;
:meth:`~ReplicaPoolFactory.build_hand` is the same for a hand-config ``[[models]]`` model.
:meth:`~ReplicaPoolFactory.context_tokens` (and ``hand_context_tokens``) asks the engine what
window a request would get from the model so built, without building anything.

Both read ``config.toml``'s ``[engines.<engine>]`` table as defaults for that engine's options
(``[engines.vllm] memory_margin_gib``): a model's own option wins, and the table is read again
whenever a pool is built.

A catalog text model's ``[context."<id>"]`` (``ctx_size``, ``parallel``, ``kv_cache_type``;
``ContextStore``) is laid over its catalog variant's by its engine, which checks it; the memory
placement asks of it then follows its KV cache: the catalog's figure, less the cache of the
catalog's own window, plus the cache of the configured one, wherever the engine can tell both;
an engine that can serve a shorter window where that is beyond the machine's budget does so
(``TextEngine.fitted``, vllm-metal).

A pool admits what its engine batches (``Engine.sequence_limit``: llama.cpp's ``-np`` slots,
vLLM's ``--max-num-seqs``; one request for an engine that does not batch), and runs as many
replicas at once as ``[replicas."<id>"] max`` allows (``ReplicaStore``; 1 unless set), for a
catalog model and a hand ``[[models]]`` one alike. A pool that may run more than one is given a
:class:`~omnia_infer.router.Router` built from ``[routing]`` and its
``[routing."<id>"]`` (``RoutingStore``); a pool of one replica has none, and routes as before.
Under tenancy (``[tenants]``, ``fair_queues``) every pool's waiting rooms are fair across tenants.
A pool whose engines stream KV events (``Engine.publishes_kv_events``, D25) is given a
``PromptKeyer``: the routing process's own tokenizer lanes when the ``[kv]`` extra is installed and
the model's tokenizer files are on this machine (D31; ``[engines.vllm] local_tokenizer = false``
turns it off), the engine's ``/tokenize`` otherwise, each said once in the log.

What an engine needs is asked of the engine: no engine and no kind of model is named here.

Holds: ``PendingRegistration`` (a built pool, ready to register) and ``ReplicaPoolFactory``.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.coordinator.replicas.pool import ReplicaPool
from omnia_infer.core.errors import ConfigError
from omnia_infer.core.home.tables import (
    ContextStore,
    ReplicaStore,
    RoutingSettings,
    RoutingStore,
    TomlTable,
)
from omnia_infer.engines.builds.requirements import BinaryRequirement, GpuLibsRequirement
from omnia_infer.engines.launch import EngineEnv, ServedModel
from omnia_infer.engines.registry import ENGINES
from omnia_infer.library.catalog.offer import HostMemory
from omnia_infer.router import Router
from omnia_infer.router.prompts import EngineTokenizer, PromptKeyer, TokenizerFiles

if TYPE_CHECKING:
    from omnia_infer.core.contracts.engine.launch import WorkerLaunch
    from omnia_infer.core.devices import Device
    from omnia_infer.core.devices.compatibility.environment import Environment
    from omnia_infer.core.home import HomeLayout
    from omnia_infer.core.home.tables.models.hand_written import ModelSpec as HandModelSpec
    from omnia_infer.engines.base import Engine
    from omnia_infer.library.catalog.models import ModelSpec, ModelVariant
    from omnia_infer.library.install.state import InstallRecord
    from omnia_infer.router.prompts import TokenizerPool

_LOG = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class PendingRegistration:
    """A built :class:`ReplicaPool`, ready for :meth:`~omnia_infer.coordinator.model_manager.
    ModelManager.register`: what a :class:`ReplicaPoolFactory` (a catalog model's factory, or a
    hand config's) hands back, so the caller never has to know how either was built."""

    ref: ModelRef
    kind: str
    pool: ReplicaPool
    probe_name: str
    #: Which engine this pool launches through (``EngineService.remove_env()``'s own check, D7: an
    #: env a live pool still needs must never be deleted, catalog-tracked or not).
    engine_name: str


class ReplicaPoolFactory:
    def __init__(self, home: "HomeLayout", install_record: "InstallRecord",
                environment: "Environment", *, cpu_probe_name: str = "cpu",
                gpu_probe_name: str = "nvidia",
                context_store: Optional[ContextStore] = None,
                replica_store: Optional[ReplicaStore] = None,
                routing_store: Optional[RoutingStore] = None,
                resend_unsent: bool = False, fair_queues: bool = False,
                tokenizer_pool: Callable[[], Optional["TokenizerPool"]] = lambda: None) -> None:
        """``resend_unsent``: every pool sends again a request that never reached an engine
        (agent processes only, ``ReplicaPool``). ``fair_queues``: every pool's waiting rooms
        order requests across tenants (tenancy only). ``tokenizer_pool()``: the routing
        process's tokenizer lanes, made at the first pool that keys prompts (None: the
        ``[kv]`` extra is not installed)."""
        self.home = home
        self.install_record = install_record
        self.environment = environment
        self.cpu_probe_name = cpu_probe_name
        self.gpu_probe_name = gpu_probe_name
        self.context_store = context_store or ContextStore(home.config_file)
        self.replica_store = replica_store or ReplicaStore(home.config_file)
        self.routing_store = routing_store or RoutingStore(home.config_file)
        self.resend_unsent = resend_unsent
        self.fair_queues = fair_queues
        self._tokenizer_pool = tokenizer_pool

    def build(self, spec: "ModelSpec", mode: Mode, variant: "ModelVariant") -> PendingRegistration:
        engine = ENGINES.get(variant.engine)()
        env = EngineEnv(self._env_root(variant.engine), self.home.model_cache,
                        self._library_dirs(engine, mode), self._binary_path(engine, mode))
        return self._pending(engine, self.served(spec, mode, variant, engine), env,
                             self.cpu_probe_name if mode is Mode.CPU else self.gpu_probe_name)

    def build_hand(self, spec: "HandModelSpec") -> PendingRegistration:
        """A hand-config ``[[models]]`` model (vLLM/SDXL, unchanged since 0.5): its own
        ``engine`` and ``[models.options]`` are used as-is, never resolved through the catalog
        — but its environment falls back to the gateway's own interpreter the SAME way a
        catalog pick's does (§2.9), through the one place that already knows how
        (:meth:`_env_root`), so the two can never drift apart either. Unlike a catalog pick
        (always ``prepare()``-d first, so its dedicated venv is there or ``requirements()``
        already said why not), a hand model's own engine may never have gone through
        ``EngineInstaller`` at all — e.g. vLLM pip-installed beside the gateway, 0.5's own
        convention, with no ``install_record`` entry either — so this also falls back to the
        gateway's own interpreter when nothing was ever installed into a dedicated venv.

        Raises:
            KeyError: ``spec.engine`` names no registered engine.
        """
        engine = ENGINES.get(spec.engine)()
        model = self._served_hand(spec)
        env = EngineEnv(self._env_root(spec.engine, fallback_if_uninstalled=True),
                        self.home.model_cache, binary_path=self._binary_path(engine,
                                                                             Mode(model.mode)))
        return self._pending(engine, model, env, spec.probe or (
            self.gpu_probe_name if model.mode == "gpu" else self.cpu_probe_name))

    def _pending(self, engine: "Engine", model: ServedModel, env: EngineEnv,
                 probe_name: str) -> PendingRegistration:
        """The pool that serves ``model`` with ``engine`` in ``env``."""
        def launch_factory(port: int, device: "Device", offload: float = 0.0):
            placed = engine.offloaded(model, offload) if offload else model
            return self._gauged(engine.launch(placed, device, env, port), engine)

        pool = ReplicaPool(model.id, model.required_mib,
                          launch_factory=launch_factory,
                          max_concurrency=engine.sequence_limit(model),
                          max_replicas=model.max_replicas,
                          offloadable=model.mode == "gpu" and engine.can_offload(model),
                          routing=self._routing(model),
                          keeps_connections=engine.keeps_connections,
                          resend_unsent=self.resend_unsent, fair_queues=self.fair_queues)
        pool.prompts = self._keyer(engine, model)
        return PendingRegistration(ModelRef(model.id, Mode(model.mode)), model.kind, pool,
                                   probe_name, engine.registry_name)

    @staticmethod
    def _gauged(launch: "WorkerLaunch", engine: "Engine") -> "WorkerLaunch":
        """``launch`` with its engine's gauges, unless the launch names gauges of its own (a
        launch knows its run best; it is never overwritten)."""
        if launch.gauges.path:
            return launch
        return dataclasses.replace(launch, gauges=engine.gauges)

    def _routing(self, model: ServedModel) -> Optional[RoutingSettings]:
        """``model``'s routing profile; None where it runs as one replica, which routes as
        before. A router is built from it once and dropped, so a profile that cannot build
        stops the pool's build here, as before.

        Raises:
            ConfigError: its ``[routing]`` settings cannot be read or built.
        """
        if model.max_replicas <= 1:
            return None
        settings = self.routing_store.settings(model.id)
        Router.from_settings(settings, model=model.id)
        return settings

    def check_routing(self) -> None:
        """``[routing]`` and every ``[routing."<id>"]`` read, and a router built from each
        (``serve``'s start).

        Raises:
            ConfigError: for the first that cannot be built.
        """
        self.routing_store.check()
        for model_id in ("", *self.routing_store.model_ids()):
            Router.from_settings(self.routing_store.settings(model_id), model=model_id)

    def context_tokens(self, spec: "ModelSpec", mode: Mode, variant: "ModelVariant") -> int:
        """The tokens one request to ``spec`` in ``mode`` may hold, prompt and output together,
        as :meth:`build` would launch it now; 0 for a kind with none, or for options a launch
        would refuse."""
        engine = ENGINES.get(variant.engine)()
        try:
            return engine.context_tokens(self.served(spec, mode, variant, engine))
        except ConfigError:
            return 0

    def hand_context_tokens(self, spec: "HandModelSpec") -> int:
        """:meth:`context_tokens` for a hand-config ``[[models]]`` model.

        Raises:
            KeyError: ``spec.engine`` names no registered engine.
        """
        engine = ENGINES.get(spec.engine)()
        try:
            return engine.context_tokens(self._served_hand(spec))
        except ConfigError:
            return 0

    def served(self, spec: "ModelSpec", mode: Mode, variant: "ModelVariant",
               engine: Optional["Engine"] = None) -> ServedModel:
        """``spec`` in ``mode`` as :meth:`build` launches it now: its variant's options and
        context, the operator's ``[context."<id>"]`` laid over it where its engine has one, and
        the device memory that needs.

        Raises:
            ConfigError: its options, or its context settings, cannot be run.
        """
        engine = engine or ENGINES.get(variant.engine)()
        needs_mib = variant.needs(mode).needs_mib if mode is Mode.GPU else 0
        catalog = ServedModel(id=spec.id, kind=spec.kind.value, mode=mode.value,
                              required_mib=needs_mib, ctx_size=variant.ctx_size,
                              parallel=variant.parallel,
                              max_replicas=self.replica_store.max_replicas(spec.id),
                              server_args=variant.server_args,
                              options=self._options(spec, mode, variant, engine),
                              extensions=variant.extensions,
                              additional_config=variant.additional_config)
        settings = self.context_store.settings(spec.id) if engine.has_context else None
        if not settings:
            return catalog
        served = engine.with_context(catalog, settings, variant.context_length)
        if not needs_mib:
            return served
        before, after = engine.kv_cache_mib(catalog), engine.kv_cache_mib(served)
        if before is None or after is None:
            return served
        served = dataclasses.replace(served, required_mib=max(1, needs_mib - before + after))
        budget = HostMemory.budget(self.environment, mode).mib
        return engine.fitted(served, budget) if budget else served

    def _served_hand(self, spec: "HandModelSpec") -> ServedModel:
        # A hand config has no catalog mode: it is served on whatever probe it names (0.5's own
        # [devices] probe = "cpu" rule), "gpu" otherwise — every hand config on record is GPU.
        mode = "cpu" if spec.probe == "cpu" else "gpu"
        return ServedModel(id=spec.id, kind=spec.kind, mode=mode, required_mib=spec.required_mib,
                           max_replicas=self.replica_store.max_replicas(spec.id),
                           options={**self._engine_defaults(spec.engine), **spec.options})

    def _env_root(self, engine_name: str, *, fallback_if_uninstalled: bool = False) -> Path:
        """An install record entry always means the dedicated env."""
        entry = self.install_record.read().get(engine_name)
        dedicated = self.home.engine_dir(engine_name) / "env"
        if fallback_if_uninstalled and entry is None and not EngineEnv(
                dedicated, self.home.model_cache).installed:
            # build_hand() only (§2.9): no install record at all, and no dedicated venv on disk
            # either — the gateway's own interpreter is the only place this engine could be.
            return Path(sys.exec_prefix)
        return dedicated

    def _library_dirs(self, engine: "Engine", mode: Mode) -> tuple[str, ...]:
        plan = engine.requirements(mode, self.environment)
        return tuple(str(self.home.cuda_dir / step.version) for step in plan.steps
                    if isinstance(step, GpuLibsRequirement))

    def _binary_path(self, engine: "Engine", mode: Mode) -> str:
        """``engine``'s own server program: an operator's (``[devices] operator_binaries``), else
        where this machine's build keeps it under the env root (the ``BinaryRequirement``
        ``EngineInstaller`` unpacked); "" for an engine with none."""
        operators = self.environment.operator_binaries.get(engine.registry_name, "")
        plan = engine.requirements(mode, self.environment)
        return operators or next((step.binary_path for step in plan.steps
                                  if isinstance(step, BinaryRequirement)), "")

    def _options(self, spec: "ModelSpec", mode: Mode, variant: "ModelVariant",
                 engine: "Engine") -> dict:
        """What the catalog says, then what its engine adds for this machine, then the
        operator's defaults for the engine."""
        weights_dir = self.home.model_dir(spec.kind.value, spec.id)
        return {**self._engine_defaults(variant.engine),
                **engine.catalog_options(variant, mode, weights_dir), **variant.options}

    def _keyer(self, engine: "Engine", model: ServedModel) -> Optional[PromptKeyer]:
        """How ``model``'s prompts are keyed when its engines stream KV events: the routing
        process's lanes, else (None) the engine's ``/tokenize``; the reason said once."""
        if not engine.publishes_kv_events(model):
            return None
        tokenizer = engine.local_tokenizer(model)
        if not tokenizer:
            _LOG.info("[%s] prompts are tokenised by the engine ([engines.%s] "
                      "local_tokenizer = false)", model.id, engine.registry_name)
            return None
        lanes = self._tokenizer_pool()
        if lanes is None:
            _LOG.info("[%s] prompts are tokenised by the engine (install omnia-infer[kv] to "
                      "tokenise them here)", model.id)
            return None
        files = TokenizerFiles.locate(tokenizer, hub_cache=self._hub_cache(), args=(
            *model.server_args, *model.options.get("extra_args", ())))
        if files is None:
            _LOG.info("[%s] prompts are tokenised by the engine (its tokenizer files are not "
                      "on this machine, or its arguments override them)", model.id)
            return None
        _LOG.info("[%s] prompts are tokenised here, by %d tokenizer lane(s)", model.id,
                  lanes.lanes)
        return PromptKeyer(model.id, files, lanes, EngineTokenizer())

    @staticmethod
    def _hub_cache() -> Path:
        """Where a hand config's repo id is cached: the Hugging Face cache this process's
        environment names, as vLLM would find it."""
        if os.environ.get("HF_HUB_CACHE"):
            return Path(os.environ["HF_HUB_CACHE"])
        home = os.environ.get("HF_HOME") or os.path.join(
            os.environ.get("XDG_CACHE_HOME") or os.path.join(Path.home(), ".cache"),
            "huggingface")
        return Path(home) / "hub"

    def _engine_defaults(self, engine_name: str) -> dict:
        """``[engines.<engine_name>]`` in ``config.toml``: defaults for that engine's options."""
        table = TomlTable(self.home.config_file, "engines").read().get(engine_name, {})
        return dict(table) if isinstance(table, dict) else {}
