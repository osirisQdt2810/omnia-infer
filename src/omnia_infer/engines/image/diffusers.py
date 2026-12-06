"""diffusers: SDXL-Turbo and the like. No CPU build worth offering (``viable=False``, §2.4)."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, ClassVar

from omnia_infer_client.schemas.common import Mode

from omnia_infer.engines.image.base import ImageEngine
from omnia_infer.engines.platform_build import PlatformBuild
from omnia_infer.engines.registry import register_engine
from omnia_infer.engines.requirements import InstallPlan, PipLockRequirement
from omnia_infer.engines.worker_launch import WorkerLaunch
from omnia_infer.environment import PlatformPattern

if TYPE_CHECKING:
    from omnia_infer.config.sections.served_model import ServedModel
    from omnia_infer.devices import Device
    from omnia_infer.environment import Environment
    from omnia_infer.install.env.engine_env import EngineEnv


def _plan(env: "Environment") -> InstallPlan:
    return InstallPlan((PipLockRequirement("diffusers", env.platform.os, env.platform.arch,
                                          env.platform.accelerator, download_mib=3200),))


def _cpu_plan(env: "Environment") -> InstallPlan:
    return InstallPlan((PipLockRequirement("diffusers", env.platform.os, env.platform.arch,
                                          "cpu", download_mib=2600),))


@dataclasses.dataclass(frozen=True)
class DiffusersOptions:
    #: e.g. "stabilityai/sdxl-turbo".
    model: str
    steps: int = 4
    #: Components live in system RAM and move to the card only for their step (CUDA only).
    cpu_offload: bool = True


@register_engine("diffusers")
class DiffusersEngine(ImageEngine):
    label: ClassVar[str] = "diffusers"
    Options = DiffusersOptions

    builds: ClassVar[tuple[PlatformBuild, ...]] = (
        PlatformBuild(Mode.CPU, _cpu_plan, PlatformPattern.ANY, viable=False),
        PlatformBuild(Mode.GPU, _plan, PlatformPattern(accelerator="cuda")),
        PlatformBuild(Mode.GPU, _plan, PlatformPattern(accelerator="rocm")),
        PlatformBuild(Mode.GPU, _plan, PlatformPattern(accelerator="metal")),
    )

    def launch(self, model: "ServedModel", device: "Device", env: "EngineEnv",
               port: int) -> WorkerLaunch:
        options = self.check_options(model)
        argv = (str(env.python), "-m", "omnia_infer.workers.image.image_main", "--model",
               options.model, "--host", "127.0.0.1", "--port", str(port),
               "--steps", str(options.steps), "--device", device.backend,
               *(() if options.cpu_offload else ("--no-cpu-offload",)))
        return WorkerLaunch(argv=argv, env={"HF_HUB_CACHE": str(env.model_cache / "huggingface"
                                                                / "hub")})

    def weights_options(self, weights_dir, variant) -> dict:
        return {"model": weights_dir.name}
