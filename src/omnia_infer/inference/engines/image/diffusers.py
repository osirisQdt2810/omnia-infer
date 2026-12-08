"""diffusers: SDXL-Turbo and the like. No CPU build worth offering (``viable=False``, §2.4).

Holds: ``DiffusersOptions``, ``DiffusersEngine``.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, ClassVar

from omnia_infer.client.schemas.values import Mode
from omnia_infer.devices.machine import PlatformPattern
from omnia_infer.inference.engines.base import ImageEngine, register_engine
from omnia_infer.inference.engines.launch import WorkerLaunch
from omnia_infer.inference.engines.platform_build import PlatformBuild
from omnia_infer.inference.engines.requirements import (
    InstallPlan,
    PipLockRequirement,
    PythonRequirement,
)

if TYPE_CHECKING:
    from omnia_infer.devices import Device
    from omnia_infer.devices.machine import Environment
    from omnia_infer.inference.engines.launch import EngineEnv, ServedModel

#: diffusers' checked-in GPU locks are all resolved for exactly this interpreter (``uv pip
#: compile --python-version 3.13``): a gateway running any other Python must get a provisioned
#: 3.13 instead of handing its own interpreter to pip.
_PYTHON_RANGE = PythonRequirement((3, 13), (3, 14))


def _plan(env: "Environment") -> InstallPlan:
    return InstallPlan((_PYTHON_RANGE, PipLockRequirement(
        "diffusers", env.platform.os, env.platform.arch, env.platform.accelerator,
        download_mib=3200)))


def _cpu_plan(env: "Environment") -> InstallPlan:
    return InstallPlan((PipLockRequirement("diffusers", env.platform.os, env.platform.arch,
                                          "cpu", download_mib=2600),))


@dataclasses.dataclass(frozen=True)
class DiffusersOptions:
    #: A catalog pick's local weights directory (``weights_options``, below) or a hand config's
    #: own HF repo id, e.g. "stabilityai/sdxl-turbo" (self-fetched by diffusers, unmanaged, §7).
    model: str
    steps: int = 4
    #: Components live in system RAM and move to the card only for their step (CUDA only).
    cpu_offload: bool = True
    #: Set only by ``WorkerPoolFactory`` for a catalog pick, never by hand (``weights_options``):
    #: ``model`` is already the weights ``FetchWeightsStep`` wrote, so the worker is forced
    #: offline instead of re-resolving it through the hub on every launch.
    offline: bool = False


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
        argv = (str(env.python), "-m", "omnia_infer.workers.image", "--model",
               options.model, "--host", "127.0.0.1", "--port", str(port),
               "--steps", str(options.steps), "--device", device.backend,
               *(() if options.cpu_offload else ("--no-cpu-offload",)))
        # Only a catalog pick (``offline``) gets an HF_HUB_CACHE of ours: a hand config's own
        # HF repo id self-fetches exactly as before, into whatever cache (or none) the
        # gateway's own environment already names — never overridden here.
        launch_env = {}
        if options.offline:
            launch_env["HF_HUB_CACHE"] = str(env.model_cache / "huggingface" / "hub")
            launch_env["HF_HUB_OFFLINE"] = "1"
            launch_env["TRANSFORMERS_OFFLINE"] = "1"
        return WorkerLaunch(argv=argv, env=launch_env)

    def can_offload(self, model: "ServedModel") -> bool:
        return True

    def offloaded(self, model: "ServedModel", share: float) -> "ServedModel":
        """Its components wait in system RAM, each moved to the GPU only for its own step."""
        return self._with_offload(model, share, cpu_offload=True)

    def weights_options(self, weights_dir, variant) -> dict:
        return {"model": str(weights_dir), "offline": True}
