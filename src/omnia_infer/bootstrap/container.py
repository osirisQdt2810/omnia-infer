"""``Container``: the ONE place that constructs every service, wired by constructor injection.

Everything else — every service, every router — receives its collaborators; nothing but this
class reaches into a registry or builds a concrete class by name (DIP, §3.1).
"""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path
from typing import Mapping, Optional

import omnia_infer
from omnia_infer.auth import LegacyKey, Lockout, TokenStore
from omnia_infer.bootstrap.worker_pool_factory import WorkerPoolFactory
from omnia_infer.catalog import ModelCatalog
from omnia_infer.catalog.offer import AvailabilityResolver, BackendResolver, ModelFilter, ModelOffer
from omnia_infer.devices import DEVICE_PROBES, MachineProbe
from omnia_infer.environment import Environment
from omnia_infer.home import DevicesStore, HomeLayout, SelectionStore
from omnia_infer.home.toml_table import TomlTable
from omnia_infer.install import (
    EngineInstaller,
    EngineUninstaller,
    InstallRecord,
    ModelInstaller,
    ModelLibrary,
)
from omnia_infer.install.fetch.pinned_fetch import PinnedFetch
from omnia_infer.services.admin import (
    ControlService,
    EngineService,
    MachineService,
    ModelLibraryService,
    SelectionService,
    SettingsService,
)
from omnia_infer.services.admin.library_dependencies import CatalogLookup, EngineInstallation
from omnia_infer.services.inference import InferenceService, ModelResolver, VoiceDirectory
from omnia_infer.services.jobs import JobBoard
from omnia_infer.serving import ConfigSwap, ModelManager

_LOG = logging.getLogger(__name__)

#: ``MachineReport``/``Platform``'s accelerator family -> the ``DeviceProbe`` that serves it.
_ACCELERATOR_PROBES = {"cuda": "nvidia", "metal": "apple", "rocm": "rocm", "vulkan": "vulkan"}


class Container:
    def __init__(self, home_root: Path, *, server_source: Optional[Path] = None,
                client_source: Optional[Path] = None, public_docs: bool = True,
                model_filter_raw: Optional[str] = None,
                operator_binaries: Optional[Mapping[str, str]] = None,
                shared_gpus: bool = False, single_device: bool = False) -> None:
        self.home = HomeLayout(home_root)
        self.home.ensure()
        self.version = omnia_infer.__version__
        self.public_docs = public_docs
        self.devices_store = DevicesStore(self.home.config_file)

        from omnia_infer import platforms as _platforms  # noqa: F401 - registers device probes

        report = MachineProbe().report()
        # The home's own [devices] operator_binaries (init --llamacpp-binary, or a migration
        # that adopted one already on disk) unless the caller is explicit (tests, mainly).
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

        import omnia_infer_client

        server_source = server_source or Path(omnia_infer.__file__).parent
        client_source = client_source or Path(omnia_infer_client.__file__).parent
        self.engine_installer = EngineInstaller(self.home.root, self.home.model_cache,
                                                self.version, server_source, client_source)
        self.model_installer = ModelInstaller(self.engine_installer, PinnedFetch())

        self.job_board = JobBoard()
        gpu_probe_name = _ACCELERATOR_PROBES.get(self.environment.platform.accelerator)
        probes = {"cpu": DEVICE_PROBES.get("cpu")()}
        if gpu_probe_name is not None:
            probes[gpu_probe_name] = DEVICE_PROBES.get(gpu_probe_name)()
        self.model_manager = ModelManager(probes, single_device=single_device,
                                          exclusive=not shared_gpus)
        self.engine_service = EngineService(self.install_record, self.model_library,
                                            self.engine_uninstaller, self.home.engines_dir,
                                            self.model_manager)
        self.machine_service = MachineService(MachineProbe())
        self.config_swap = ConfigSwap()
        self.selection_store = SelectionStore(self.home.config_file)
        self.worker_pool_factory = WorkerPoolFactory(
            self.home, self.install_record, self.environment, cpu_probe_name="cpu",
            gpu_probe_name=gpu_probe_name or "nvidia")

        self.selection_service = SelectionService(
            self.catalog, self.model_offer, self.model_library, self.home, self.model_manager,
            self.config_swap, self.selection_store, self.model_installer,
            self.worker_pool_factory, self.job_board, model_filter=self.model_filter)
        catalog_lookup = CatalogLookup(self.catalog, self.model_offer, self.availability,
                                       self.model_filter)
        engine_installation = EngineInstallation(self.engine_installer, self.install_record,
                                                 self.model_installer, self.version)
        self.library_service = ModelLibraryService(
            catalog_lookup, engine_installation, self.model_library, self.home, self.job_board,
            self.engine_service, self.model_manager)
        self.settings_service = SettingsService(self.home.settings_file)
        self.control_service = ControlService(self.model_manager, self.job_board, self.version,
                                              self.model_filter.raw)

        self.model_resolver = ModelResolver(self.model_manager)
        self.inference_service = InferenceService(self.model_manager, self.model_resolver,
                                                   self.model_library, self.job_board)
        self.voice_directory = VoiceDirectory(self.catalog, self.model_manager)

        self.tokens = TokenStore(self.home.tokens_file)
        legacy_key = LegacyKey(self.home.state_dir / "api-key.txt").read()
        if legacy_key:
            import contextlib

            with contextlib.suppress(ValueError):
                # 0.5's single key did everything a token can; adopted with both scopes.
                self.tokens.adopt(LegacyKey.TOKEN_NAME, legacy_key, admin=True)
        self.lockout = Lockout()

    def _warn_if_filter_matches_nothing(self) -> None:
        from omnia_infer_client.schemas.common import Mode

        if not self.model_filter.raw:
            return
        if not any(self.model_filter.offered(spec, mode) for spec in self.catalog.models()
                  for mode in (Mode.CPU, Mode.GPU)):
            _LOG.warning("the model filter %r matches no pinned model", self.model_filter.raw)

    def migrate(self) -> bool:
        """Run :class:`~omnia_infer.home.migration.HomeMigrationV05` on this home once
        (``serve``, after ``HomeLock``; ``init``, on a home that already exists): whether it
        did anything. ``operator_binaries`` may have just changed (an adopted llama-server),
        so :attr:`environment` (and the factory built from it) is refreshed either way."""
        from omnia_infer.home.migration import HomeMigrationV05

        migration = HomeMigrationV05(self.home, self.selection_store, self.devices_store,
                                     self.install_record, self.model_library, self.catalog,
                                     self.backend_resolver, self.version)
        migrated = migration.run(self.environment)
        self.environment = dataclasses.replace(
            self.environment, operator_binaries=self.devices_store.operator_binaries())
        self.worker_pool_factory.environment = self.environment
        return migrated

    def restore_selection(self) -> None:
        """Register every served model into :attr:`model_manager` again — a restarted gateway
        otherwise serves nothing until the next ``PUT /admin/selection`` (§2.6). Hand-config
        ``[[models]]`` (vLLM/SDXL, unchanged since 0.5) register first, each on its own port
        with its own engine; the catalog's own ``[selection]`` follows, through the SAME
        ``WorkerPoolFactory`` a pick uses.
        """
        for spec in self._hand_config_models():
            self._register_hand_model(spec)
        for kind, choice in self._selected_choices():
            self._register_selected(kind, choice)

    def _hand_config_models(self) -> list:
        """A hand-written ``[[models]]`` list from this home's own ``config.toml`` — vLLM/SDXL,
        unchanged since 0.5: its own ``engine``, ``port`` and ``[models.options]`` are read
        as-is, never resolved through the catalog. Empty where there is none (a config.toml
        with ``[selection]`` only, the common case)."""
        try:  # stdlib from 3.11
            import tomllib
        except ModuleNotFoundError:  # pragma: no cover - depends on the interpreter
            import tomli as tomllib  # type: ignore[no-redef]

        from omnia_infer.config.errors import ConfigError
        from omnia_infer.config.reader import SectionReader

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

    def _register_hand_model(self, spec) -> None:
        from omnia_infer.config.sections.served_model import ServedModel
        from omnia_infer.engines import ENGINES
        from omnia_infer.install.env.engine_env import EngineEnv
        from omnia_infer.serving.worker_pool import WorkerPool

        try:
            engine_cls = ENGINES.get(spec.engine)
        except KeyError:
            _LOG.warning("restore: %r names an unknown engine %r; not served", spec.id,
                        spec.engine)
            return
        engine = engine_cls()
        env_root = self.home.engine_dir(spec.engine) / "env"
        # A hand config has no catalog mode: it is served on whatever probe it names (0.5's own
        # [devices] probe = "cpu" rule), "gpu" otherwise — every hand config on record is GPU.
        mode = "cpu" if spec.probe == "cpu" else "gpu"
        served_model = ServedModel(id=spec.id, kind=spec.kind, mode=mode,
                                   required_mib=spec.required_mib, options=spec.options)
        probe_name = spec.probe or (self.worker_pool_factory.gpu_probe_name if mode == "gpu"
                                    else self.worker_pool_factory.cpu_probe_name)

        def launch_factory(port, device):
            env_obj = EngineEnv(env_root, self.home.model_cache)
            return engine.launch(served_model, device, env_obj, port)

        pool = WorkerPool(spec.id, spec.required_mib, self.home.logs_dir,
                          launch_factory=launch_factory, max_concurrency=engine.max_concurrency)
        self.model_manager.register(spec.id, spec.kind, pool, probe_name, mode == "gpu",
                                    spec.engine)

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

    def _register_selected(self, kind: str, choice) -> None:
        from omnia_infer_client.schemas.common import Mode

        spec = self.catalog.get(choice.model)
        mode = Mode(choice.mode)
        variant = self.model_offer.try_resolve(spec, mode, self.environment)
        if variant is None:
            _LOG.warning("restore: %r has no engine for %s here; not served", spec.id,
                        choice.mode)
            return
        registration = self.worker_pool_factory.build(spec, mode, variant)
        self.model_manager.register(registration.model_id, kind, registration.pool,
                                    registration.probe_name, registration.on_gpu,
                                    registration.engine_name)

    async def model_manager_start_reaper(self) -> None:
        from omnia_infer.serving import IdleReaper

        self.idle_reaper = IdleReaper(self.model_manager.pools,
                                      self.settings_service.idle_timeout_seconds_on)
        self.idle_reaper.start()

    async def model_manager_shutdown(self) -> None:
        if hasattr(self, "idle_reaper"):
            await self.idle_reaper.stop()
        await self.model_manager.shutdown()
