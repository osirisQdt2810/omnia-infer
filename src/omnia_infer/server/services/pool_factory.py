"""``WorkerPoolFactory``: a resolved catalog model -> a :class:`~omnia_infer.inference.serving.WorkerPool`,
wired to launch for real — the weights path ``FetchWeightsStep`` actually wrote, the engine's
own environment (its dedicated venv), an operator's own binary,
and the CUDA libraries an ``EngineInstaller`` actually placed under ``<home>/bin/cuda/<version>``.

The ONE place this is done (§2.6, D7): the pick path (``SelectionService``) and the restart
restore (``services.admin.restore.SelectionRestorer``) both build the SAME pool the SAME way
(:meth:`~WorkerPoolFactory.build`), so a model served right after a pick and one re-served
after a restart cannot drift apart; :meth:`~WorkerPoolFactory.build_hand` is the same promise
for a hand-config ``[[models]]`` model.

Both read ``config.toml``'s ``[engines.<engine>]`` table as defaults for that engine's options
(``[engines.vllm] memory_margin_gib``): a model's own option wins, and the table is read again
whenever a pool is built.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.home.tables import TomlTable
from omnia_infer.inference.engines import ENGINES
from omnia_infer.inference.engines.launch import EngineEnv, ServedModel
from omnia_infer.inference.engines.requirements import GpuLibsRequirement
from omnia_infer.inference.serving.replicas.pool import PendingRegistration, WorkerPool

if TYPE_CHECKING:
    from omnia_infer.core.home import HomeLayout
    from omnia_infer.core.home.hand_models import ModelSpec as HandModelSpec
    from omnia_infer.devices import Device
    from omnia_infer.devices.machine import Environment
    from omnia_infer.inference.catalog.models import ModelSpec, ModelVariant
    from omnia_infer.inference.install.state import InstallRecord

#: Offloads every layer to the GPU; llama.cpp clamps to what the model actually has.
_ALL_GPU_LAYERS = 999


class WorkerPoolFactory:
    def __init__(self, home: "HomeLayout", install_record: "InstallRecord",
                environment: "Environment", *, cpu_probe_name: str = "cpu",
                gpu_probe_name: str = "nvidia") -> None:
        self.home = home
        self.install_record = install_record
        self.environment = environment
        self.cpu_probe_name = cpu_probe_name
        self.gpu_probe_name = gpu_probe_name

    def build(self, spec: "ModelSpec", mode: Mode,
             variant: "ModelVariant") -> PendingRegistration:
        kind = spec.kind.value
        engine = ENGINES.get(variant.engine)()
        env_root = self._env_root(variant.engine)
        library_dirs = self._library_dirs(engine, mode)
        options = self._options(spec, kind, mode, variant, engine)
        needs_mib = variant.needs(mode).needs_mib if mode is Mode.GPU else 0
        served_model = ServedModel(id=spec.id, kind=kind, mode=mode.value,
                                   required_mib=needs_mib, ctx_size=variant.ctx_size,
                                   server_args=variant.server_args, options=options)

        def launch_factory(port: int, device: "Device"):
            env_obj = EngineEnv(env_root, self.home.model_cache, library_dirs)
            return engine.launch(served_model, device, env_obj, port)

        pool = WorkerPool(spec.id, needs_mib, self.home.logs_dir, launch_factory=launch_factory,
                          max_concurrency=engine.max_concurrency)
        probe_name = self.cpu_probe_name if mode is Mode.CPU else self.gpu_probe_name
        return PendingRegistration(spec.id, kind, pool, probe_name, mode is Mode.GPU,
                                   variant.engine)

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
        env_root = self._env_root(spec.engine, fallback_if_uninstalled=True)
        # A hand config has no catalog mode: it is served on whatever probe it names (0.5's own
        # [devices] probe = "cpu" rule), "gpu" otherwise — every hand config on record is GPU.
        mode = "cpu" if spec.probe == "cpu" else "gpu"
        served_model = ServedModel(id=spec.id, kind=spec.kind, mode=mode,
                                   required_mib=spec.required_mib,
                                   options={**self._engine_defaults(spec.engine), **spec.options})
        probe_name = spec.probe or (self.gpu_probe_name if mode == "gpu" else self.cpu_probe_name)

        def launch_factory(port: int, device: "Device"):
            env_obj = EngineEnv(env_root, self.home.model_cache)
            return engine.launch(served_model, device, env_obj, port)

        pool = WorkerPool(spec.id, spec.required_mib, self.home.logs_dir,
                          launch_factory=launch_factory, max_concurrency=engine.max_concurrency)
        return PendingRegistration(spec.id, spec.kind, pool, probe_name, mode == "gpu",
                                   spec.engine)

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

    def _library_dirs(self, engine, mode: Mode) -> tuple[str, ...]:
        plan = engine.requirements(mode, self.environment)
        return tuple(str(self.home.cuda_dir / step.version) for step in plan.steps
                    if isinstance(step, GpuLibsRequirement))

    def _options(self, spec: "ModelSpec", kind: str, mode: Mode, variant: "ModelVariant",
                engine) -> dict:
        options = dict(variant.options)
        if "hf_repo" not in options:
            # llamacpp's own escape hatch: an ``hf_repo`` option means "llama-server downloads
            # this itself", so no local weights path is wanted at all (every other engine never
            # sets this key, so the guard is a no-op for them).
            weights_dir = self.home.model_dir(kind, spec.id)
            for key, value in engine.weights_options(weights_dir, variant).items():
                options.setdefault(key, value)
        if variant.engine == "llamacpp":
            self._llamacpp_extras(mode, options)
        for key, value in self._engine_defaults(variant.engine).items():
            options.setdefault(key, value)
        return options

    def _engine_defaults(self, engine_name: str) -> dict:
        """``[engines.<engine_name>]`` in ``config.toml``: defaults for that engine's options."""
        table = TomlTable(self.home.config_file, "engines").read().get(engine_name, {})
        return dict(table) if isinstance(table, dict) else {}

    def _llamacpp_extras(self, mode: Mode, options: dict) -> None:
        operator_binary = self.environment.operator_binaries.get("llamacpp", "")
        if operator_binary:
            options["binary"] = operator_binary
        if mode is Mode.GPU:
            options.setdefault("gpu_layers", _ALL_GPU_LAYERS)
