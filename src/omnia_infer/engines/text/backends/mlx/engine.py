"""MLX's own ``mlx_lm.server``: Apple Silicon's native framework — GPU only (§2.4).

It is started through our extension (``extensions/omnia_ext/mlx``) where the environment has it: the
model then answers to its id (``mlx_lm.server`` alone loads whatever a request's ``model`` names,
and the gateway names the id) and runs the kernels its catalog variant lists. Without it, the
stock server.

Holds: ``MlxOptions``, ``MlxEngine``.
"""

from __future__ import annotations

import dataclasses
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, ClassVar

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.contracts.engine.launch import WorkerLaunch
from omnia_infer.core.devices.compatibility.environment import PlatformPattern
from omnia_infer.engines.base import register_engine
from omnia_infer.engines.builds.platforms import PlatformBuild
from omnia_infer.engines.builds.requirements import (
    InstallPlan,
    PipLockRequirement,
    PythonRequirement,
)
from omnia_infer.engines.extension import EngineExtension
from omnia_infer.engines.text.base import TextEngine

if TYPE_CHECKING:
    from omnia_infer.core.contracts.engine.launch import EngineEnv, ServedModel
    from omnia_infer.core.devices import Device
    from omnia_infer.core.devices.compatibility.environment import Environment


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

    extension: ClassVar[EngineExtension] = EngineExtension("mlx")

    def launch(self, model: "ServedModel", device: "Device", env: "EngineEnv",
               port: int) -> WorkerLaunch:
        options = self.check_options(model)
        server_args = ("--model", options.model, "--host", "127.0.0.1", "--port", str(port),
                       "--max-tokens", str(options.max_tokens))
        if self.extension.installed(env):
            argv = self.extension.command(env, model, server_args)
        else:
            argv = (str(env.python), "-m", "mlx_lm.server", *server_args)
        return WorkerLaunch(argv=argv, env={"HF_HUB_CACHE": str(env.model_cache / "huggingface"
                                                                / "hub")})

    def catalog_options(self, variant, mode, weights_dir) -> dict:
        """A catalog pick's folder: the variant's files sit in one folder of the model's own
        (``mlx/``), which ``mlx_lm`` loads as a local path."""
        assets = getattr(variant, "assets", ())
        if not assets:
            return {}
        return {"model": str(weights_dir / PurePosixPath(assets[0].path).parent)}
