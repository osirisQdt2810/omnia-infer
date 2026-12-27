"""MLX's own ``mlx_lm.server``: Apple Silicon's native framework — GPU only (§2.4).

An env that holds the mlx extension (its wheels are the plan's last steps, D41) launches every
model through the extension's own launcher, ``python -m omnia_ext_mlx``: it answers to the model's
id (``--served-model-name``; ``mlx_lm.server`` alone loads whatever a request's ``model`` names,
and the gateway names the id), and runs the ops of a catalog variant's ``extensions``
(``--ops``) with their options (``--additional-config``, the variant's ``additional_config``);
the argv says all of it (D14). An env prepared before the extension existed runs the
stock server.

Holds: ``MlxOptions``, ``MlxEngine``.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, ClassVar

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.contracts.engine.launch import WorkerLaunch
from omnia_infer.core.devices.compatibility.environment import PlatformPattern
from omnia_infer.engines.base import register_engine
from omnia_infer.engines.builds.pins import EXTENSIONS
from omnia_infer.engines.builds.platforms import PlatformBuild
from omnia_infer.engines.builds.requirements import (
    InstallPlan,
    PipLockRequirement,
    PythonRequirement,
)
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
        *EXTENSIONS.get("mlx", ()),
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

    #: The import package the extension's wheel puts in the env (``omnia-ext-mlx``).
    EXTENSION_PACKAGE: ClassVar[str] = "omnia_ext_mlx"

    def launch(self, model: "ServedModel", device: "Device", env: "EngineEnv",
               port: int) -> WorkerLaunch:
        options = self.check_options(model)
        server_args = ("--model", options.model, "--host", "127.0.0.1", "--port", str(port),
                       "--max-tokens", str(options.max_tokens))
        if (env.site_dir / self.EXTENSION_PACKAGE).is_dir():
            argv = (str(env.python), "-m", self.EXTENSION_PACKAGE, "--served-model-name",
                    model.id, *self._extension_args(model), "--", *server_args)
        else:
            argv = (str(env.python), "-m", "mlx_lm.server", *server_args)
        return WorkerLaunch(argv=argv, env={"HF_HUB_CACHE": str(env.model_cache / "huggingface"
                                                                / "hub")})

    @staticmethod
    def _extension_args(model: "ServedModel") -> tuple[str, ...]:
        """``--ops`` and, when it has any, ``--additional-config`` (JSON, keys sorted)."""
        if not model.extensions:
            return ()
        args: tuple[str, ...] = ("--ops", ",".join(model.extensions))
        if model.additional_config:
            args += ("--additional-config",
                     json.dumps(model.additional_config, sort_keys=True, separators=(",", ":")))
        return args

    def weights_options(self, weights_dir, variant) -> dict:
        """A catalog pick's folder: the variant's files sit in one folder of the model's own
        (``mlx/``), which ``mlx_lm`` loads as a local path."""
        assets = getattr(variant, "assets", ())
        if not assets:
            return {}
        return {"model": str(weights_dir / PurePosixPath(assets[0].path).parent)}
