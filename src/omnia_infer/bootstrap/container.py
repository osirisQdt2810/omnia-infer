"""``Container``: the ONE place that constructs every service, wired by constructor injection.

Everything else — every service, every router — receives its collaborators; nothing but this
class reaches into a registry or builds a concrete class by name (DIP, §3.1).

With ``agents="per-gpu"`` (``serve --agents per-gpu``, §5.5 phase 2) it also builds the agent
processes' side of the coordinator: the directory, the fleet, the control service and the
``RemoteAgent`` the model manager coordinates; an agent lost makes the model manager revive its
replicas elsewhere. With ``[nodes] listen`` (phase 3) other machines' agents join too: their
token store, the TLS listener they dial, and the routes to their proxies; ``agents="none"``
runs no agent of its own, only theirs. With ``local`` (the default) none of it exists.

With a ``[tenants]`` table (tenancy, D22-D24) it builds the quota ledger and its in-process gate,
the tenants' metrics and usage books, and makes every pool's waiting rooms fair; the agents'
listener then also serves the ledger's ``Lease``. Without it none of that exists, and the server
answers exactly as before.

With ``workers`` above 1 (``[gateway] workers``, ``serve --workers``; 0.18, D27-D30) it builds
the supervisor's side of the gateway workers: the run's control listener (the route table's
``Watch``, the quota ``Lease``) even without agent processes, the admission broker over the
model manager, and the gateway channel the workers hold; ``/metrics`` then sums every worker's
registry into this one. With 1 (the default) none of it exists.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import logging
import secrets
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Mapping, Optional

import omnia_infer
from omnia_infer.agent.local.in_process import LocalAgent
from omnia_infer.agent.processes.engine_process import ProcessHost
from omnia_infer.coordinator.admin.control.service import ControlService
from omnia_infer.coordinator.admin.engines.service import EngineService
from omnia_infer.coordinator.admin.jobs import JobBoard
from omnia_infer.coordinator.admin.machine.service import MachineService
from omnia_infer.coordinator.admin.models.service import (
    CatalogLookup,
    EngineInstallation,
    ModelLibraryService,
    SpeedCalibration,
)
from omnia_infer.coordinator.admin.nodes.service import NodeService
from omnia_infer.coordinator.admin.settings.service import SettingsService
from omnia_infer.coordinator.admin.tenants.service import TenantService
from omnia_infer.coordinator.metrics import (
    CalibrationMetrics,
    QuotaLeaseMetrics,
    RouteTableMetrics,
    ServingMetrics,
)
from omnia_infer.coordinator.model_manager import ModelManager
from omnia_infer.coordinator.models.installed import InstalledModels
from omnia_infer.coordinator.models.pool_factory import ReplicaPoolFactory
from omnia_infer.coordinator.quota.books import UsageBooks
from omnia_infer.coordinator.quota.ledger import QuotaLedger
from omnia_infer.core.devices import DEVICE_PROBES, MachineProbe
from omnia_infer.core.devices.compatibility.environment import Environment
from omnia_infer.core.errors import ConfigError
from omnia_infer.core.home import (
    DevicesStore,
    HomeLayout,
    ModelsDirResolver,
    NodesStore,
    QueueStore,
    TenantStore,
)
from omnia_infer.core.home.tables import TomlTable
from omnia_infer.core.home.tokens import TokenStore
from omnia_infer.core.telemetry import MetricRegistry
from omnia_infer.gateway.api.openai.audio.sound_alikes.table import SoundAlikeTable
from omnia_infer.gateway.api.policy import Lockout
from omnia_infer.gateway.metrics import GatewayMetrics
from omnia_infer.gateway.pipeline.dispatch import Dispatch
from omnia_infer.gateway.pipeline.inference import InferenceService, ModelResolver, VoiceDirectory
from omnia_infer.gateway.quota.gate import QuotaGate
from omnia_infer.gateway.quota.metrics import TenantMetrics
from omnia_infer.library.catalog import ModelCatalog
from omnia_infer.library.catalog.offer import (
    AvailabilityResolver,
    BackendResolver,
    ModelFilter,
    ModelOffer,
    SpeedEstimator,
)
from omnia_infer.library.catalog.retired import RETIRED
from omnia_infer.library.install import EngineInstaller, EngineUninstaller, ModelInstaller
from omnia_infer.library.install.fetch.pinned import PinnedFetch
from omnia_infer.library.install.state import CalibrationBook, InstallRecord, ModelLibrary
from omnia_infer.router.prompts import TokenizerPool

if TYPE_CHECKING:
    from omnia_infer.coordinator.agents import AgentDirectory
    from omnia_infer.coordinator.gateways.channel import GatewayChannel
    from omnia_infer.core.contracts.agent.node import NodeAgent
    from omnia_infer.core.contracts.gateway.messages import Welcome
    from omnia_infer.core.devices import DeviceProbe
    from omnia_infer.core.home import NodeSettings
    from omnia_infer.gateway.metrics import GatewayProcessMetrics

_LOG = logging.getLogger(__name__)
#: ``serve --agents``: one process (0.12's); an agent process per GPU and one for the CPU; or
#: none of this host's own, only other machines' (``[nodes]``).
AGENT_LAYOUTS = ("local", "per-gpu", "none")


class Container:
    def __init__(self, home_root: Path, *, server_source: Optional[Path] = None,
                public_docs: bool = True,
                model_filter_raw: Optional[str] = None,
                operator_binaries: Optional[Mapping[str, str]] = None,
                shared_gpus: bool = False, models_dir: str | Path | None = None,
                agents: str = "local", gpus: Optional[tuple[int, ...]] = None,
                workers: int = 1) -> None:
        """``models_dir``: ``serve --models-dir``, the weights folder ahead of
        ``OMNIA_INFER_MODELS_DIR`` and ``[paths] models`` (``ModelsDirResolver``).
        ``agents``: ``serve --agents`` (:data:`AGENT_LAYOUTS`); ``gpus``: ``serve --gpus``, the
        GPU indices this server may use (None: every one). ``workers``: gateway worker
        processes (1: none, this process serves).

        Raises:
            ConfigError: an unknown agent layout, a GPU index this machine does not have, or
                ``--agents none`` without ``[nodes]``. With ``local`` (every command but
                ``serve``'s other layouts) ``[nodes]`` is not read; ``serve`` refuses that pair
                itself.
        """
        if agents not in AGENT_LAYOUTS:
            raise ConfigError(f"--agents must be one of {', '.join(AGENT_LAYOUTS)}, "
                              f"not {agents!r}")
        self.home = HomeLayout(home_root, ModelsDirResolver(home_root).resolve(models_dir))
        self.home.ensure()
        #: ``[nodes]``: other machines' agents join (None: they do not, or ``local``).
        self.node_settings = (NodesStore(self.home.config_file).settings()
                              if agents != "local" else None)
        if self.node_settings is None and agents == "none":
            raise ConfigError("--agents none serves only other machines' agents: set "
                              "[nodes] listen")
        self.version = omnia_infer.__version__
        self.public_docs = public_docs
        self.devices_store = DevicesStore(self.home.config_file)
        #: The one registry ``/metrics`` renders: serving and the gateway both record into it.
        self.metrics = MetricRegistry()
        self.serving_metrics = ServingMetrics(self.metrics)
        self.gateway_metrics = GatewayMetrics(self.metrics, self.version)
        self.calibration_metrics = CalibrationMetrics(self.metrics)
        self._tenancy()

        from omnia_infer.core.devices.base import device_probes

        device_probes()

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
        self._warn_of_what_is_gone()
        self.install_record = InstallRecord(self.home.install_record_file)
        self.backend_resolver = BackendResolver(backends_table, self.install_record.unable)
        self.model_offer = ModelOffer(self.backend_resolver)
        #: What calibration measured here (1.1, D40), and the estimate it corrects.
        self.calibration_book = CalibrationBook(self.home.calibration_file)
        self.speed_estimator = SpeedEstimator(calibrated=self.calibration_book.efficiency)
        self.availability = AvailabilityResolver(self.backend_resolver, self.model_filter,
                                                 speeds=self.speed_estimator)

        self.model_library = ModelLibrary(self.home.library_file)
        self.engine_uninstaller = EngineUninstaller()

        server_source = server_source or Path(omnia_infer.__file__).parent
        self.engine_installer = EngineInstaller(self.home.root, self.home.model_cache,
                                                self.version, server_source)
        self.model_installer = ModelInstaller(self.engine_installer, PinnedFetch())

        self.job_board = JobBoard()
        gpu_probe_name = next((name for name, probe in DEVICE_PROBES.items() if probe.accelerator
                               and probe.accelerator == self.environment.platform.accelerator),
                              None)
        probes = {"cpu": DEVICE_PROBES.get("cpu")()}
        if gpu_probe_name is not None:
            probes[gpu_probe_name] = DEVICE_PROBES.get(gpu_probe_name)()
        self._pin_gpus(probes.get(gpu_probe_name or ""), gpus)
        user_exclusive = self.devices_store.exclusive()
        #: ``serve --agents``; with ``per-gpu`` or ``none`` the agents' side below is built.
        self.agents = agents
        #: Where the agents (and gateway workers) dial: the control listener's URL, set by the
        #: gateway's shape once it is bound.
        self.agents_url = ""
        #: The run's secret, on the control listener (agent processes or gateway workers).
        self.run_secret = ""
        self.agent_directory: Optional["AgentDirectory"] = None
        self.agent_fleet = self.agent_control = self.node_listener = self.node_routes = None
        self.node_control = None
        self.node_tokens: Optional[TokenStore] = None
        agent_factory = (
            self._agent_side(probes, gpu_probe_name) if agents != "local" else
            lambda replicas: LocalAgent(probes, ProcessHost(self.home.logs_dir),
                                       exclusive=not shared_gpus,
                                       user_exclusive=user_exclusive, processes=replicas))
        self.model_manager = ModelManager(
            probes, max_gpus=self.devices_store.max_gpus(),
            max_offload=self.devices_store.max_offload(),
            load_wait_seconds=QueueStore(self.home.config_file).load_wait_seconds(),
            metrics=self.serving_metrics, agent_factory=agent_factory)
        if self.agent_directory is not None:
            self.agent_directory.on_lost(lambda _agent_id: self.model_manager.revive())
        for control in (self.agent_control, self.node_control):
            if control is not None:  # the agents' KV events (D25), on both listeners
                control.serve_kv(self.model_manager.kv_feed)
        if self.agent_control is not None:
            # This host's agents' listener serves the route table too; a desktop never does.
            self.agent_control.serve_routes(self.model_manager.routes)
            RouteTableMetrics(self.metrics, self.model_manager.routes)
            if self.quota_ledger is not None:
                self.agent_control.serve_quota(self.quota_ledger)
                QuotaLeaseMetrics(self.metrics, self.quota_ledger)
        self.engine_service = EngineService(self.install_record, self.engine_uninstaller,
                                            self.home.engines_dir, self.model_manager)
        self.machine_service = MachineService(MachineProbe(user_exclusive=user_exclusive))
        #: The routing process's tokenizer lanes (D31): made at the first pool that keys.
        self.tokenizer_pool: Optional[TokenizerPool] = None
        self.pool_factory = ReplicaPoolFactory(
            self.home, self.install_record, self.environment, cpu_probe_name="cpu",
            gpu_probe_name=gpu_probe_name or "nvidia", resend_unsent=agents != "local",
            fair_queues=self.tenancy, tokenizer_pool=self._lanes)
        self.installed_models = InstalledModels(
            self.catalog, self.model_offer, self.availability, self.model_library, self.home,
            self.engine_service, self.model_manager, self.pool_factory,
            self.environment, self.model_filter,
            cluster=self.model_manager.agent if self.node_settings is not None else None)
        catalog_lookup = CatalogLookup(self.catalog, self.model_offer, self.availability,
                                       self.model_filter)
        engine_installation = EngineInstallation(self.engine_installer, self.install_record,
                                                 self.model_installer, self.version)
        dispatch = Dispatch(self.model_manager.admission)
        self.library_service = ModelLibraryService(
            catalog_lookup, engine_installation, self.model_library, self.home, self.job_board,
            self.engine_service, self.model_manager, self.installed_models,
            calibration=SpeedCalibration(self.calibration_book, self.speed_estimator,
                                         dispatch.forward, self.calibration_metrics))
        self.settings_service = SettingsService(self.home.settings_file)
        self.control_service = ControlService(self.model_manager, self.installed_models,
                                              self.job_board, self.version,
                                              self.model_filter.raw,
                                              routes=self.model_manager.routes)
        self.node_service = NodeService(self.agent_directory)

        self.model_resolver = ModelResolver(self.installed_models)
        self.inference_service = InferenceService(
            dispatch, self.model_resolver, self.gateway_metrics, self.serving_metrics,
            quota=self.quota_gate, tenant_metrics=self.tenant_metrics)
        self.voice_directory = VoiceDirectory(self.catalog, self.installed_models)
        self.sound_alikes = SoundAlikeTable()

        self.tokens = TokenStore(self.home.tokens_file)
        self.lockout = Lockout()
        self.tenant_service = TenantService(TenantStore(self.home.config_file), self.tokens,
                                            self.quota_ledger, self.quota_gate)
        #: Gateway worker processes (1: none); with more, the supervisor's side below.
        self.gateway_workers = workers
        self.gateway_channel: Optional["GatewayChannel"] = None
        self.process_metrics: Optional["GatewayProcessMetrics"] = None
        #: Where gateway workers relay what they do not serve, and how the listening socket is
        #: shared with a worker's pid (Windows): both set by ``MultiProcessGateway``.
        self.admin_url = ""
        self.listen_share: Callable[[int], str] = lambda _pid: ""
        if workers > 1:
            self._gateway_side()

    def _gateway_side(self) -> None:
        """The supervisor's side of the gateway workers (D27-D30): the control listener's
        route table and quota leases (one of its own without agent processes), the admission
        broker, the gateway channel, and their metrics."""
        from omnia_infer.coordinator.agents.listener.control import AgentControl, RunSecret
        from omnia_infer.coordinator.gateways.broker import AdmissionBroker
        from omnia_infer.coordinator.gateways.channel import GatewayChannel
        from omnia_infer.gateway.metrics import GatewayProcessMetrics

        if self.agent_control is None:
            self.run_secret = secrets.token_urlsafe(32)
            self.agent_control = AgentControl(None, RunSecret(self.run_secret))
            self.agent_control.serve_routes(self.model_manager.routes)
            RouteTableMetrics(self.metrics, self.model_manager.routes)
            if self.quota_ledger is not None:
                self.agent_control.serve_quota(self.quota_ledger)
                QuotaLeaseMetrics(self.metrics, self.quota_ledger)
        self.process_metrics = GatewayProcessMetrics(self.metrics, "supervisor",
                                                     supervisor=True)
        self.gateway_channel = GatewayChannel(
            AdmissionBroker(self.model_manager.admission), self.installed_models, self.run_secret,
            version=self.version, welcome=self._welcome, on_forget=self._forget_gateway,
            metrics=self.process_metrics)

    def _welcome(self, pid: int) -> "Welcome":
        """What a gateway worker of ``pid`` is told once it is taken."""
        from omnia_infer.core.contracts.gateway.messages import Welcome

        nodes = self.node_settings
        ca = Path(nodes.ca).read_text(encoding="utf-8") if nodes is not None and nodes.ca \
            else ""
        return Welcome(self.model_manager.routes.epoch, self.tenancy, ca, self.agents_url,
                       self.admin_url, self.listen_share(pid))

    def _forget_gateway(self, worker_id: str) -> None:
        """A gateway worker is gone: what it held of the tenants' allowances is dropped."""
        if self.quota_ledger is not None:
            self.quota_ledger.forget(worker_id)

    def _tenancy(self) -> None:
        """``[tenants]``: the quota ledger (its books read back), its in-process gate and the
        tenants' metrics; all None, and :attr:`tenancy` False, without the table.

        Raises:
            ConfigError: ``[tenants]`` cannot be used as written.
        """
        settings = TenantStore(self.home.config_file).settings()
        #: Whether ``[tenants]`` was there at the start: tokens' tenants, fair rooms, quotas.
        self.tenancy = settings is not None
        self.usage_books: Optional[UsageBooks] = None
        self.quota_ledger: Optional[QuotaLedger] = None
        self.quota_gate: Optional[QuotaGate] = None
        self.tenant_metrics: Optional[TenantMetrics] = None
        self._books_task: Optional[asyncio.Task] = None
        if settings is None:
            return
        self.usage_books = UsageBooks(self.home.usage_file)
        self.quota_ledger = QuotaLedger(settings, books=self.usage_books.read())
        self.quota_gate = QuotaGate(self.quota_ledger)
        self.tenant_metrics = TenantMetrics(self.metrics, self.quota_gate)

    def _lanes(self) -> Optional[TokenizerPool]:
        """The tokenizer lanes (D31), made at the first pool that keys prompts; None without
        the ``[kv]`` extra. A desktop never makes them."""
        if self.tokenizer_pool is None and TokenizerPool.available():
            self.tokenizer_pool = TokenizerPool()
        return self.tokenizer_pool

    async def _close_books(self) -> None:
        """Stop the books' minute writes and write them once more, after any write still under
        way (tenancy only); a failure is logged and the shutdown goes on."""
        if self._books_task is not None:
            self._books_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._books_task
            self._books_task = None
        if self.usage_books is not None and self.quota_ledger is not None:
            await self.usage_books.save(self.quota_ledger.books())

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

    def _agent_side(self, probes: Mapping[str, "DeviceProbe"], gpu_probe_name: Optional[str]
                    ) -> Callable[[Callable], "NodeAgent"]:
        """The agents' side of the coordinator: the directory (with its metrics); with
        ``per-gpu`` the fleet that runs an agent per GPU and one for the CPU and the control
        service that hears them, sharing this run's secret; with ``[nodes]`` the nodes' side
        (:meth:`_nodes`). The factory of the ``RemoteAgent`` the model manager coordinates."""
        from omnia_infer.bootstrap.commands.node.agent.command import AgentCommand
        from omnia_infer.coordinator.agents import (
            AgentDirectory,
            AgentFleet,
            AgentMetrics,
            RemoteAgent,
        )
        from omnia_infer.coordinator.agents.listener.control import AgentControl, RunSecret

        nodes = self.node_settings
        plan = AgentFleet.plan(probes, gpu_probe_name) if self.agents == "per-gpu" else ()
        directory = AgentDirectory(**self._nodes(nodes, probes) if nodes else {})
        self.agent_directory = directory
        if nodes:
            self.node_listener = self._node_listener(nodes, directory)
        directory.metrics = AgentMetrics(
            self.metrics, directory.counts, agents=[spec.agent_id for spec in plan],
            nodes=directory.node_rows if nodes else None,
            node_names=lambda: [row["name"] for row in self.node_tokens.names()]
            if self.node_tokens is not None else [])
        if plan:
            secret = self.run_secret = secrets.token_urlsafe(32)
            home = self.home.root
            self.agent_fleet = AgentFleet(
                plan, lambda spec, url: AgentCommand.command_line(spec, url, home=home),
                directory, secret=secret, logs_dir=self.home.logs_dir)
            self.agent_control = AgentControl(directory, RunSecret(secret))
            _LOG.info("agent processes: %s", ", ".join(spec.agent_id for spec in plan))
        slices = tuple(dict.fromkeys((*(probes if plan else ()),
                                      *((nodes.slices or tuple(probes)) if nodes else ()))))
        local_only = self._local_only
        held = ({"local_holds": self._held_here, "node_slices": nodes.slices or tuple(probes)}
                if nodes else {})
        return lambda replicas: RemoteAgent(directory, slices=slices, processes=replicas,
                                           local_only=local_only, **held)

    def _node_listener(self, nodes: "NodeSettings", directory: "AgentDirectory"):
        """The listener other machines' agents dial, over TLS, each known by its node token."""
        from omnia_infer.bootstrap.listener import SideListener
        from omnia_infer.coordinator.agents.listener.app import AgentApp
        from omnia_infer.coordinator.agents.listener.control import AgentControl, NodeTokens

        control = self.node_control = AgentControl(directory, NodeTokens(self.node_tokens))
        return SideListener(AgentApp(control).build(), host=nodes.host, port=nodes.port,
                            certfile=nodes.tls_cert, keyfile=nodes.tls_key)

    def _held_here(self, engine: str, mode: str, model: str) -> bool:
        """Whether this host itself can run ``model`` on ``engine`` in ``mode``: its engine
        prepared (or an operator's binary) and its weights here. A hand ``[[models]]`` entry
        (registered as one, even under a catalog id) is this host's own."""
        from omnia_infer.agent.host.holdings import Holdings

        if self.installed_models.is_hand(model) \
                or model not in {spec.id for spec in self.catalog.models()}:
            return True
        held = Holdings(self.install_record, self.model_library, self.home.model_cache).read()
        return ((engine in self.environment.operator_binaries or held.holds_engine(engine, mode))
                and held.holds_model(model))

    def _local_only(self, engine: str) -> bool:
        """An engine this host runs from an operator's own binary: its path no node has."""
        return engine in self.environment.operator_binaries

    def _nodes(self, nodes: "NodeSettings", probes: Mapping[str, "DeviceProbe"]) -> dict:
        """``[nodes]``: the nodes' token store and the routes to their proxies; the directory's
        arguments for them."""
        from omnia_infer.coordinator.agents import NodeRoutes, NodeTerms
        from omnia_infer.core.contracts.engine.launch import HostPaths

        if self.home.root.resolve() == self.home.model_cache.resolve():
            raise ConfigError("[nodes] needs a weights folder apart from the home itself: "
                              "a launch sent to a node names each by its own token")
        store = TokenStore(self.home.node_tokens_file)
        self.node_tokens = store
        self.node_routes = NodeRoutes(
            verify=NodeRoutes.context(nodes.ca),
            on_unreachable=lambda node, epoch: self.agent_directory.lose(
                node, "unreachable", epoch=epoch))
        terms = NodeTerms(NodeTerms.minor(self.version), self.environment.platform.family,
                          nodes.slices or tuple(probes))
        _LOG.info("remote nodes dial %s:%d (%s)", nodes.host, nodes.port,
                  "TLS" if nodes.tls_cert else "plain, loopback only")
        return {"node_lease_seconds": nodes.lease_seconds, "terms": terms,
                "routes": self.node_routes,
                "paths": HostPaths(str(self.home.root), str(self.home.model_cache)),
                "issued": lambda node: any(r["name"] == node for r in store.names())}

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

    def _warn_of_what_is_gone(self) -> None:
        """The config may name a model or an engine that an older version had."""
        for name in sorted(RETIRED.keys() & TomlTable.words(self.home.config_file)):
            _LOG.warning("config.toml names %r. %s", name, RETIRED[name])

    def refresh_environment(self) -> None:
        """Before any pool is built (``serve``, after ``HomeLock``): read the home's
        ``[devices] operator_binaries`` again — another ``init --llamacpp-binary`` may have
        changed them since this container was built, so :attr:`environment` and the factory
        built from it follow — and point every engine env the install record names at this
        version's worker package (an env prepared by an older version still names its own), an
        engine that was a part of another in that version among them."""
        self.environment = dataclasses.replace(
            self.environment, operator_binaries=self.devices_store.operator_binaries())
        self.pool_factory.environment = self.environment
        self.installed_models.environment = self.environment
        self.engine_installer.take_over(self.install_record, self.environment)
        engines = self.install_record.read()
        for name, entry in engines.items():
            if entry.unable:
                _LOG.warning("%s cannot run here (%s); a model's next engine runs it", name,
                             entry.unable)
        self.engine_installer.refresh_worker_package(engines)

    def check_context(self) -> None:
        """Before serving: every ``[context."<id>"]`` (and ``OMNIA_INFER_CTX_SIZE``) can run
        on the models installed here (``InstalledModels.check_context``), every
        ``[replicas."<id>"]`` reads, and ``[routing]`` (with each ``[routing."<id>"]``) builds
        a router.

        Raises:
            ConfigError: one cannot.
        """
        self.installed_models.check_context()
        self.pool_factory.replica_store.check()
        self.pool_factory.check_routing()
        TenantStore(self.home.config_file).check()

    def register_hand_models(self) -> None:
        """Register the home's hand-config ``[[models]]`` (at start); every catalog model is
        registered by :class:`InstalledModels` the first time a request names it."""
        self.installed_models.register_hand_models()

    async def render_metrics(self) -> str:
        """``/metrics``: this process's registry, as Prometheus text; with gateway workers,
        every worker's summed into it."""
        if self.gateway_channel is None:
            return self.metrics.render()
        from omnia_infer.core.telemetry.merge import MergedExposition

        return MergedExposition.render(self.metrics, await self.gateway_channel.families())

    async def model_manager_start_reaper(self) -> None:
        from omnia_infer.coordinator.placement.idle_reaper import IdleReaper

        self.idle_reaper = IdleReaper(self.model_manager.pools,
                                      self.settings_service.idle_timeout_seconds_on)
        self.idle_reaper.start()

    async def start_agents(self) -> None:
        """Watch the agents' leases; with ``--agents per-gpu`` start their processes, pointed
        at :attr:`agents_url` (not waiting for them to register: the server listens only once
        its startup is over); with ``[nodes]`` open the listener other machines' agents dial.
        Nothing in one process."""
        if self.agent_directory is None:
            return
        self.agent_directory.start()
        self.model_manager.start_retiring()
        if self.agent_fleet is not None:
            await self.agent_fleet.start(self.agents_url)
        if self.node_listener is not None:
            await self.node_listener.start()

    async def start_kv(self) -> None:
        """Relay this machine's engines' KV events into the routers, in process (D25): only
        when this process is the agent; agent processes relay their own."""
        self.model_manager.start_kv()

    async def start_books(self) -> None:
        """Tenancy: write the usage books every minute; nothing without ``[tenants]``."""
        if self.usage_books is not None and self.quota_ledger is not None:
            self._books_task = asyncio.create_task(self.usage_books.keep(self.quota_ledger))

    async def model_manager_shutdown(self) -> None:
        """Answer every route-table watch at once (a long-poll never holds the shutdown), write
        the usage books (tenancy), stop the idle reaper, then every model. With agents: no
        agent lost from here on is revived, each of this host's agents stops its own models
        and exits, every run on a node is unloaded over its still open listener, then that
        listener closes, the routes to the nodes are let go, and the lease watch stops; last,
        the tokenizer lanes."""
        self.model_manager.routes.close()
        await self._close_books()
        if hasattr(self, "idle_reaper"):
            await self.idle_reaper.stop()
        if self.agent_directory is not None:
            self.agent_directory.close()
        if self.agent_fleet is not None:
            await self.agent_fleet.stop()
        await self.model_manager.shutdown()
        if self.node_listener is not None:
            await self.node_listener.stop()
        if self.node_routes is not None:
            await self.node_routes.aclose()
        if self.agent_directory is not None:
            await self.agent_directory.stop()
        if self.tokenizer_pool is not None:
            await self.tokenizer_pool.aclose()
