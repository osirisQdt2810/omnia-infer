"""``diffusers``: what the gateway knows of it. On a processor a picture takes too long to offer."""

from __future__ import annotations

from typing import Any, ClassVar

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.devices.compatibility.environment import PlatformPattern
from omnia_infer.engines.base import register_engine
from omnia_infer.engines.builds.platforms import PlatformBuild
from omnia_infer.engines.image.backends.diffusers.options import DiffusersOptions
from omnia_infer.engines.image.base import ImageEngine


@register_engine("diffusers")
class DiffusersEngine(ImageEngine):
    label: ClassVar[str] = "diffusers"
    worker: ClassVar[str] = "DiffusersGenerator"
    Options = DiffusersOptions
    builds: ClassVar[tuple[PlatformBuild, ...]] = (
        PlatformBuild.locked(Mode.CPU, "diffusers", download_mib=2600, viable=False),
        *(PlatformBuild.locked(Mode.GPU, "diffusers", accelerator=name, download_mib=3200,
                               pattern=PlatformPattern(accelerator=name))
          for name in ("cuda", "rocm", "metal")),
    )

    def catalog_options(self, variant, mode, weights_dir) -> dict[str, Any]:
        return {"model": str(weights_dir), "offline": True}

    def weights_dir(self, model, env) -> str:
        return self.check_options(model).model

    def worker_settings(self, model, device) -> dict[str, Any]:
        return {**super().worker_settings(model, device), "device": device.backend}

    def worker_env(self, model, env) -> dict[str, str]:
        # A repository a person wrote is fetched into whatever cache the server's own environment
        # names, or none: that is theirs to say.
        if not self.check_options(model).offline:
            return {}
        return {"HF_HUB_CACHE": str(env.model_cache / "huggingface" / "hub"),
                "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
