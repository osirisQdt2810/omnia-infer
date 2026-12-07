"""MLX's own ``mlx_lm.server``: Apple Silicon's native framework — GPU only (§2.4)."""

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


#: mlx's checked-in lock is resolved for exactly this interpreter (``uv pip compile
#: --python-version 3.13``): a gateway running any other Python must get a provisioned 3.13
#: instead of handing its own interpreter to pip.
_PYTHON_RANGE = PythonRequirement((3, 13), (3, 14))


def _plan(env: "Environment") -> InstallPlan:
    return InstallPlan((
        _PYTHON_RANGE,
        PipLockRequirement("mlx", env.platform.os, env.platform.arch, env.platform.accelerator,
                           download_mib=180),
    ))


@dataclasses.dataclass(frozen=True)
class MlxOptions:
    #: A local path or a Hugging Face repo id.
    model: str
    #: Default cap on generated tokens when a request sets none.
    max_tokens: int = 512


@register_engine("mlx")
class MlxEngine(TextEngine):
    label: ClassVar[str] = "MLX"
    Options = MlxOptions

    builds: ClassVar[tuple[PlatformBuild, ...]] = (
        PlatformBuild(Mode.GPU, _plan, PlatformPattern("macos", "arm64", "metal")),
    )

    def launch(self, model: "ServedModel", device: "Device", env: "EngineEnv",
               port: int) -> WorkerLaunch:
        options = self.check_options(model)
        argv = (str(env.python), "-m", "mlx_lm.server", "--model", options.model,
               "--host", "127.0.0.1", "--port", str(port),
               "--max-tokens", str(options.max_tokens))
        return WorkerLaunch(argv=argv, env={"HF_HUB_CACHE": str(env.model_cache / "huggingface"
                                                                / "hub")})
