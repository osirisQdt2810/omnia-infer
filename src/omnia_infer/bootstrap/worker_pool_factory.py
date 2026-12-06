"""``WorkerPoolFactory``: a resolved catalog model -> a :class:`~omnia_infer.serving.WorkerPool`,
wired to launch for real — the weights path ``FetchWeightsStep`` actually wrote, the engine's
own environment (a dedicated venv, or an adopted ``env="gateway"``), an operator's own binary,
and the CUDA libraries an ``EngineInstaller`` actually placed under ``<home>/bin/cuda/<version>``.

The ONE place this is done (§2.6, D7): the pick path (``SelectionService``) and the restart
restore (``Container.restore_selection()``) both build the SAME pool the SAME way, so a model
served right after a pick and one re-served after a restart cannot drift apart.
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from omnia_infer_client.schemas.common import Mode

from omnia_infer.config.sections.served_model import ServedModel
from omnia_infer.engines import ENGINES
from omnia_infer.engines.requirements import GpuLibsRequirement
from omnia_infer.install.env.engine_env import EngineEnv
from omnia_infer.serving.worker_pool import WorkerPool

if TYPE_CHECKING:
    from omnia_infer.catalog.model_spec import ModelSpec
    from omnia_infer.catalog.model_variant import ModelVariant
    from omnia_infer.devices import Device
    from omnia_infer.environment import Environment
    from omnia_infer.home import HomeLayout
    from omnia_infer.install import InstallRecord

#: An engine run "straight", needing only a device and a weights path (D6: never a learner's
#: business). Merged under ``variant.options`` (the catalog's own fixed options, e.g. an
#: HF repo id), never overriding one already set there.
_WEIGHTS_OPTION = {"faster_whisper": "model", "diffusers": "model", "vllm": "model"}
#: Offloads every layer to the GPU; llama.cpp clamps to what the model actually has.
_ALL_GPU_LAYERS = 999


@dataclasses.dataclass(frozen=True)
class PendingRegistration:
    model_id: str
    kind: str
    pool: WorkerPool
    probe_name: str
    on_gpu: bool
    #: Which engine this pool launches through (``EngineService.prune()``'s own check, D7: an
    #: env a live pool still needs must never be deleted, catalog-tracked or not).
    engine_name: str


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
        options = self._options(spec, kind, mode, variant)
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

    def _env_root(self, engine_name: str) -> Path:
        entry = self.install_record.read().get(engine_name)
        if entry is not None and entry.env == "gateway":
            # A 0.5 install adopted in place (migration): the gateway's own interpreter, not a
            # dedicated venv that was never built.
            return Path(sys.exec_prefix)
        return self.home.engine_dir(engine_name) / "env"

    def _library_dirs(self, engine, mode: Mode) -> tuple[str, ...]:
        plan = engine.requirements(mode, self.environment)
        return tuple(str(self.home.cuda_dir / step.version) for step in plan.steps
                    if isinstance(step, GpuLibsRequirement))

    def _options(self, spec: "ModelSpec", kind: str, mode: Mode, variant: "ModelVariant") -> dict:
        options = dict(variant.options)
        engine_name = variant.engine
        if engine_name == "llamacpp":
            self._llamacpp_options(spec, kind, mode, variant, options)
        else:
            key = _WEIGHTS_OPTION.get(engine_name)
            if key is not None:
                options.setdefault(key, spec.id)
        return options

    def _llamacpp_options(self, spec: "ModelSpec", kind: str, mode: Mode, variant: "ModelVariant",
                         options: dict) -> None:
        if variant.assets and "model" not in options and "hf_repo" not in options:
            asset = variant.assets[0]
            options["model"] = str(self.home.model_dir(kind, spec.id) / (asset.path
                                                                          or asset.name))
        operator_binary = self.environment.operator_binaries.get("llamacpp", "")
        if operator_binary:
            options["binary"] = operator_binary
        if mode is Mode.GPU:
            options.setdefault("gpu_layers", _ALL_GPU_LAYERS)
