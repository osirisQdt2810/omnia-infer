"""MLX's own ``mlx_lm.server``: Apple Silicon's native framework — GPU only (§2.4).

It is started through our extension (``extensions/omnia_ext/mlx``) where the environment has it: the
model then answers to its id (``mlx_lm.server`` alone loads whatever a request's ``model`` names,
and the gateway names the id) and runs the kernels its catalog variant lists. Without it, the
stock server.
"""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import TYPE_CHECKING, ClassVar

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.contracts.engine.launch import WorkerLaunch
from omnia_infer.core.devices.compatibility.environment import PlatformPattern
from omnia_infer.engines.base import register_engine
from omnia_infer.engines.builds.platforms import PlatformBuild
from omnia_infer.engines.extension import EngineExtension
from omnia_infer.engines.text.backends.mlx.options import MlxOptions
from omnia_infer.engines.text.base import TextEngine

if TYPE_CHECKING:
    from omnia_infer.core.devices import Device
    from omnia_infer.engines.launch import EngineEnv, ServedModel


@register_engine("mlx")
class MlxEngine(TextEngine):
    label: ClassVar[str] = "MLX"
    Options = MlxOptions

    builds: ClassVar[tuple[PlatformBuild, ...]] = (
        PlatformBuild.locked(Mode.GPU, "mlx", accelerator="metal", download_mib=180,
                             pattern=PlatformPattern("macos", "arm64", "metal")),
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
