"""vLLM: Linux CUDA only, serving catalog *variants* rather than models of its own (D6, §2.5).

Verify on a real GPU host before the catalog prefers it over llama.cpp for a shared model
(§2.4): ``gpu_memory_utilization`` under the "one free device" rule, and the wheels on glibc
2.35 (noted; not verifiable in CI without a GPU).
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, ClassVar

from omnia_infer_client.schemas.common import Mode

from omnia_infer.devices.machine import PlatformPattern
from omnia_infer.engines.platform_build import PlatformBuild
from omnia_infer.engines.registry import register_engine
from omnia_infer.engines.requirements import InstallPlan, PipLockRequirement, PythonRequirement
from omnia_infer.engines.text.base import TextEngine
from omnia_infer.engines.worker_launch import WorkerLaunch

if TYPE_CHECKING:
    from omnia_infer.config.sections.served_model import ServedModel
    from omnia_infer.devices import Device
    from omnia_infer.devices.machine import Environment
    from omnia_infer.install.env.engine_env import EngineEnv

#: vllm's checked-in lock is resolved for exactly this interpreter (its own ``uv pip compile
#: --python-version 3.12``): a gateway running any other Python must get a provisioned 3.12
#: instead of handing its own interpreter to pip (§2.6's "no_lock_for_platform" is for a
#: missing lock, never a pip exit code 1 on a mismatched one).
_PYTHON_RANGE = PythonRequirement((3, 12), (3, 13))


def _plan(env: "Environment") -> InstallPlan:
    return InstallPlan((_PYTHON_RANGE, PipLockRequirement(
        "vllm", env.platform.os, env.platform.arch, env.platform.accelerator,
        download_mib=4200)))


@dataclasses.dataclass(frozen=True)
class VllmOptions:
    #: A catalog pick's local weights directory (``weights_options``, below) or a hand config's
    #: own HF repo id (self-fetched by vLLM, unmanaged, §7).
    model: str
    #: vLLM PREALLOCATES this share of the card; keep headroom on a shared GPU.
    gpu_memory_utilization: float = 0.9
    max_model_len: int = 4096
    extra_args: tuple[str, ...] = ()
    #: Set only by ``WorkerPoolFactory`` for a catalog pick, never by hand (``weights_options``):
    #: ``model`` is already the weights ``FetchWeightsStep`` wrote, so the worker is forced
    #: offline instead of re-resolving it through the hub on every launch.
    offline: bool = False


@register_engine("vllm")
class VllmEngine(TextEngine):
    label: ClassVar[str] = "vLLM"
    Options = VllmOptions

    builds: ClassVar[tuple[PlatformBuild, ...]] = (
        PlatformBuild(Mode.GPU, _plan, PlatformPattern("linux", "x86_64", "cuda")),
    )

    def launch(self, model: "ServedModel", device: "Device", env: "EngineEnv",
               port: int) -> WorkerLaunch:
        options = self.check_options(model)
        # ``python -m``, never the ``vllm`` console script: pip writes that script's shebang
        # with the staging venv's path, which is gone once the env is renamed into place.
        argv = (str(env.python), "-m", "vllm.entrypoints.cli.main", "serve", options.model,
               "--host", "127.0.0.1", "--port", str(port), "--served-model-name", model.id,
               "--max-model-len", str(options.max_model_len),
               "--gpu-memory-utilization", str(options.gpu_memory_utilization),
               "--tensor-parallel-size", "1",  # one device, always (the gateway's promise)
               *model.server_args, *options.extra_args)
        # Only a catalog pick (``offline``) gets an HF_HUB_CACHE of ours: a hand config's own
        # HF repo id self-fetches exactly as before, into whatever cache (or none) the
        # gateway's own environment already names — never overridden here.
        launch_env = {}
        if options.offline:
            launch_env["HF_HUB_CACHE"] = str(env.model_cache / "huggingface" / "hub")
            launch_env["HF_HUB_OFFLINE"] = "1"
            launch_env["TRANSFORMERS_OFFLINE"] = "1"
        return WorkerLaunch(argv=argv, env=launch_env)

    def weights_options(self, weights_dir, variant) -> dict:
        return {"model": str(weights_dir), "offline": True}
