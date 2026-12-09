"""``Container``: the ONE place that constructs every service, wired by constructor injection.

Everything else — every service, every router — receives its collaborators; nothing but this
class reaches into a registry or builds a concrete class by name (DIP, §3.1).

With ``agents="per-gpu"`` (``serve --agents per-gpu``, §5.5 phase 2) it also builds the agent
processes' side of the coordinator: the directory, the fleet, the control service and the
``RemoteAgent`` the model manager coordinates; an agent lost makes the model manager revive its
replicas elsewhere. With ``local`` (the default) none of it exists.
"""

from __future__ import annotations

import dataclasses
import logging
import secrets
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Mapping, Optional

import omnia_infer
from omnia_infer.core.errors import ConfigError
from omnia_infer.core.home import DevicesStore, HomeLayout, ModelsDirResolver, QueueStore
from omnia_infer.core.home.tables import TomlTable
from omnia_infer.core.telemetry import MetricRegistry
from omnia_infer.devices import DEVICE_PROBES, MachineProbe
from omnia_infer.devices.machine import Environment
from omnia_infer.inference.catalog import ModelCatalog
from omnia_infer.inference.catalog.offer import (
    AvailabilityResolver,
    BackendResolver,
    ModelFilter,
    ModelOffer,
)
from omnia_infer.inference.install import EngineInstaller, EngineUninstaller, ModelInstaller
from omnia_infer.inference.install.fetch.pinned import PinnedFetch
from omnia_infer.inference.install.state import InstallRecord, ModelLibrary
from omnia_infer.inference.serving import ModelManager, ServingMetrics
from omnia_infer.server.api.policy import Lockout
from omnia_infer.server.services.admin import (
    ControlService,
    EngineService,
    MachineService,
    ModelLibraryService,
    SettingsService,
)
from omnia_infer.server.services.admin.library import CatalogLookup, EngineInstallation
from omnia_infer.server.services.inference import InferenceService, ModelResolver, VoiceDirectory
from omnia_infer.server.services.installed_models import InstalledModels
from omnia_infer.server.services.jobs import JobBoard
from omnia_infer.server.services.metrics import GatewayMetrics
from omnia_infer.server.services.pool_factory import WorkerPoolFactory
from omnia_infer.server.services.tokens import TokenStore

if TYPE_CHECKING:
    from omnia_infer.devices import DeviceProbe
    from omnia_infer.inference.agents import NodeAgent

_LOG = logging.getLogger(__name__)
#: ``serve --agents``: one process (0.12's), or an agent process per GPU and one for the CPU.
AGENT_LAYOUTS = ("local", "per-gpu")

#: ``MachineReport``/``Platform``'s accelerator family -> the ``DeviceProbe`` that serves it.
_ACCELERATOR_PROBES = {"cuda": "nvidia", "metal": "apple", "rocm": "rocm", "vulkan": "vulkan"}


class Container:
    def __init__(self, home_root: Path, *, server_source: Optional[Path] = None,
                public_docs: bool = True,
                model_filter_raw: Optional[str] = None,
                operator_binaries: Optional[Mapping[str, str]] = None,
                shared_gpus: bool = False, models_dir: str | Path | None = None,
                agents: str = "local", gpus: Optional[tuple[int, ...]] = None) -> None:
        """``models_dir``: ``serve --models-dir``, the weights folder ahead of
        ``OMNIA_INFER_MODELS_DIR`` and ``[paths] models`` (``ModelsDirResolver``).
        ``agents``: ``serve --agents`` (:data:`AGENT_LAYOUTS`); ``gpus``: ``serve --gpus``, the
        GPU indices this server may use (None: every one).

        Raises:
            ConfigError: an unknown agent layout, or a GPU index this machine does not have.
        """
        if agents not in AGENT_LAYOUTS:
            raise ConfigError(f"--agents must be one of {', '.join(AGENT_LAYOUTS)}, "
                              f"not {agents!r}")
        self.home = HomeLayout(home_root, ModelsDirResolver(home_root).resolve(models_dir))
        self.home.ensure()
        self.version = omnia_infer.__version__
        self.public_docs = public_docs
        self.devices_store = DevicesStore(self.home.config_file)
        #: The one registry ``/metrics`` renders: serving and the gateway both record into it.
        self.metrics = MetricRegistry()
        self.serving_metrics = ServingMetrics(self.metrics)
        self.gateway_metrics = GatewayMetrics(self.metrics, self.version)

        from omnia_infer.devices import probes as _probes  # noqa: F401 - registers device probes

        report = MachineProbe().report()
        # The home's own [devices] operator_binaries (init --llamacpp-binary) unless the caller
        # is explicit (tests, mainly).
        binaries = (self.devices_store.operator_binaries() if operator_binaries is None
                   else dict(operator_binaries))
        self.environment = Environment.from_report(report, shared_gpus=shared_gpus,
                                                    operator_binaries=binaries)

        self.catalog = ModelCatalog()
        # D8/D6: [catalog] models and [backends], read the same way operator_binaries is —
        # from the home's own config.toml unless the caller is explicit (tests).
        catalog_table = TomlTable(self.home.config_file, "catalog").read()
        backends_table = TomlTable(self.home.config_file, "backends").read()
        filter_raw = (catalog_table.get("models", "") if model_filter_raw is None
                     else model_filter_raw)
        self.model_filter = ModelFilter.from_env_or_config(filter_raw)
        self._warn_if_filter_matches_nothing()
        self.backend_resolver = BackendResolver(backends_table)
        self.model_offer = ModelOffer(self.backend_resolver)
        self.availability = AvailabilityResolver(self.backend_resolver, self.model_filter)

        self.install_record = InstallRecord(self.home.install_record_file)
        self.model_library = ModelLibrary(self.home.library_file)
        self.engine_uninstaller = EngineUninstaller()

        server_source = server_source or Path(omnia_infer.__file__).parent
        self.engine_installer = EngineInstaller(self.home.root, self.home.model_cache,
                                                self.version, server_source)
        self.model_installer = ModelInstaller(self.engine_installer, PinnedFetch())

        self.job_board = JobBoard()
        gpu_probe_name = _ACCELERATOR_PROBES.get(self.environment.platform.accelerator)
        probes = {"cpu": DEVICE_PROBES.get("cpu")()}
        if gpu_probe_name is not None:
            probes[gpu_probe_name] = DEVICE_PROBES.get(gpu_probe_name)()
        self._pin_gpus(probes.get(gpu_probe_name or ""), gpus)
        user_exclusive = self.devices_store.exclusive()
        #: ``serve --agents``; with ``per-gpu`` the agent processes' side below is built.
        self.agents = agents
        #: Where the agents dial: the control listener's URL, set by ``ServerRunner``.
        self.agents_url = ""
        self.agent_directory = self.agent_fleet = self.agent_control = None
        agent_factory = (self._agent_processes(probes, gpu_probe_name)
                         if agents == "per-gpu" else None)
        self.model_manager = ModelManager(
            probes, max_gpus=self.devices_store.max_gpus(),
            max_offload=self.devices_store.max_offload(),
            load_wait_seconds=QueueStore(self.home.config_file).load_wait_seconds(),
            exclusive=not shared_gpus, user_exclusive=user_exclusive,
            metrics=self.serving_metrics, agent_factory=agent_factory)
        if self.agent_directory is not None:
            self.agent_directory.on_lost(lambda _agent_id: self.model_manager.revive())
        self.engine_service = EngineService(self.install_record, self.engine_uninstaller,
                                            self.home.engines_dir, self.model_manager)
        self.machine_service = MachineService(MachineProbe(user_exclusive=user_exclusive))
        self.worker_pool_factory = WorkerPoolFactory(
            self.home, self.install_record, self.environment, cpu_probe_name="cpu",
            gpu_probe_name=gpu_probe_name or "nvidia", resend_unsent=agents == "per-gpu")
        self.installed_models = InstalledModels(
            self.catalog, self.model_offer, self.availability, self.model_library, self.home,
            self.engine_service, self.model_manager, self.worker_pool_factory,
            self.environment, self.model_filter)
        catalog_lookup = CatalogLookup(self.catalog, self.model_offer, self.availability,
                                       self.model_filter)
        engine_installation = EngineInstallation(self.engine_installer, self.install_record,
                                                 self.model_installer, self.version)
        self.library_service = ModelLibraryService(
            catalog_lookup, engine_installation, self.model_library, self.home, self.job_board,
            self.engine_service, self.model_manager, self.installed_models)
        self.settings_service = SettingsService(self.home.settings_file)
        self.control_service = ControlService(self.model_manager, self.installed_models,
                                              self.job_board, self.version,
                                              self.model_filter.raw)

        self.model_resolver = ModelResolver(self.installed_models)
        self.inference_service = InferenceService(self.model_manager, self.model_resolver,
                                                   self.installed_models, self.gateway_metrics)
        self.voice_directory = VoiceDirectory(self.catalog, self.installed_models)

        self.tokens = TokenStore(self.home.tokens_file)
        self.lockout = Lockout()

    @staticmethod
    def _pin_gpus(probe: Optional["DeviceProbe"], gpus: Optional[tuple[int, ...]]) -> None:
        """Limit the GPU probe to ``gpus`` (``serve --gpus``); nothing when None.

        Raises:
            ConfigError: there is no GPU, or no GPU of one of those indices.
        """
        if gpus is None:
            return
        if probe is None:
            raise ConfigError("--gpus names GPUs, but this machine has no GPU to use")
        present = sorted(d.index for d in probe.list_devices())
        missing = sorted(set(gpus) - set(present))
        if missing:
            raise ConfigError(f"--gpus {','.join(map(str, missing))}: no such GPU here "
                              f"(this machine has {', '.join(map(str, present)) or 'none'})")
        probe.indices = frozenset(gpus)

    def _agent_processes(self, probes: Mapping[str, "DeviceProbe"], gpu_probe_name: Optional[str]
                         ) -> Callable[[Callable], "NodeAgent"]:
        """``--agents per-gpu``: the directory (with its metrics), the fleet that runs an agent
        per GPU and one for the CPU, the control service that hears them, all sharing this
        run's secret; the factory of the ``RemoteAgent`` the model manager coordinates."""
        from omnia_infer.inference.agents.coordinator import (
            AgentDirectory,
            AgentFleet,
            AgentMetrics,
            RemoteAgent,
        )
        from omnia_infer.server.bootstrap.commands.node.agent import AgentCommand
        from omnia_infer.server.services.agent_control import AgentControl

        plan = AgentFleet.plan(probes, gpu_probe_name)
        directory = AgentDirectory()
        directory.metrics = AgentMetrics(self.metrics, directory.counts,
                                         agents=[spec.agent_id for spec in plan])
        secret = secrets.token_urlsafe(32)
        home = self.home.root
        self.agent_directory = directory
        self.agent_fleet = AgentFleet(
            plan, lambda spec, url: AgentCommand.command_line(spec, url, home=home), directory,
            secret=secret, logs_dir=self.home.logs_dir)
        self.agent_control = AgentControl(directory, secret)
        _LOG.info("agent processes: %s", ", ".join(spec.agent_id for spec in plan))
        slices = tuple(probes)
        return lambda workers: RemoteAgent(directory, slices=slices, workers=workers)

    def _warn_if_filter_matches_nothing(self) -> None:
        """Every pattern of a multi-pattern filter is checked (never short-circuited the way
        ``any(... offered ...)`` would — that would stop at the first pattern that matched
        ANYTHING, leaving a later, genuinely dead pattern unreported): one warning per pattern
        nothing in the catalog ever matches, not one all-or-nothing warning for the whole
        filter string."""
        from omnia_infer.client.schemas.values import Mode

        if not self.model_filter.raw:
            return
        for spec in self.catalog.models():
            for mode in (Mode.CPU, Mode.GPU):
                self.model_filter.offered(spec, mode)
        for pattern in self.model_filter.unmatched_patterns():
            _LOG.warning("the model filter pattern %r matches no pinned model", pattern)

    def refresh_environment(self) -> None:
        """Before any pool is built (``serve``, after ``HomeLock``): read the home's
        ``[devices] operator_binaries`` again — another ``init --llamacpp-binary`` may have
        changed them since this container was built, so :attr:`environment` and the factory
        built from it follow — and point every engine env the install record names at this
        version's worker package (an env prepared by an older version still names its own)."""
        self.environment = dataclasses.replace(
            self.environment, operator_binaries=self.devices_store.operator_binaries())
        self.worker_pool_factory.environment = self.environment
        self.installed_models.environment = self.environment
        self.engine_installer.refresh_worker_package(self.install_record.read())

    def check_context(self) -> None:
        """Before serving: every ``[context."<id>"]`` (and ``OMNIA_INFER_CTX_SIZE``) can run
        on the models installed here (``InstalledModels.check_context``), every
        ``[replicas."<id>"]`` reads, and ``[routing]`` (with each ``[routing."<id>"]``) builds
        a router.

        Raises:
            ConfigError: one cannot.
        """
        self.installed_models.check_context()
        self.worker_pool_factory.replica_store.check()
        self.worker_pool_factory.check_routing()

    def register_hand_models(self) -> None:
        """Register the home's hand-config ``[[models]]`` (at start); every catalog model is
        registered by :class:`InstalledModels` the first time a request names it."""
        self.installed_models.register_hand_models()

    async def model_manager_start_reaper(self) -> None:
        from omnia_infer.inference.serving import IdleReaper

        self.idle_reaper = IdleReaper(self.model_manager.pools,
                                      self.settings_service.idle_timeout_seconds_on)
        self.idle_reaper.start()

    async def start_agents(self) -> None:
        """``--agents per-gpu``: watch the agents' leases and start their processes, pointed at
        :attr:`agents_url`. It does not wait for them to register: the server listens only once
        its startup is over. Nothing in one process."""
        if self.agent_fleet is None:
            return
        self.agent_directory.start()
        await self.agent_fleet.start(self.agents_url)

    async def model_manager_shutdown(self) -> None:
        """Stop the idle reaper, then every model. With agent processes: no agent lost from
        here on is revived, each agent stops its own models and exits, then the coordinator's
        handles are let go and the lease watch stops."""
        if hasattr(self, "idle_reaper"):
            await self.idle_reaper.stop()
        if self.agent_fleet is not None:
            self.agent_directory.close()
            await self.agent_fleet.stop()
        await self.model_manager.shutdown()
        if self.agent_directory is not None:
            await self.agent_directory.stop()
