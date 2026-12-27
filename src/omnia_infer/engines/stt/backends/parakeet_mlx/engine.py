"""``parakeet_mlx``: what the gateway knows of it: Parakeet TDT on Apple silicon's GPU (1.2, D45).
Its twin on the processor is ``sherpa_onnx``'s int8 export."""

from __future__ import annotations

from typing import ClassVar

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.devices.compatibility.environment import PlatformPattern
from omnia_infer.engines.base import register_engine
from omnia_infer.engines.builds.platforms import PlatformBuild
from omnia_infer.engines.stt.backends.parakeet_mlx.options import ParakeetMlxOptions
from omnia_infer.engines.stt.base import SpeechToTextEngine


@register_engine("parakeet_mlx")
class ParakeetMlxEngine(SpeechToTextEngine):
    label: ClassVar[str] = "parakeet-mlx"
    worker: ClassVar[str] = "ParakeetMlxRecogniser"
    Options = ParakeetMlxOptions
    builds: ClassVar[tuple[PlatformBuild, ...]] = (
        PlatformBuild.locked(Mode.GPU, "parakeet_mlx", accelerator="metal", download_mib=120,
                             pattern=PlatformPattern("macos", "arm64", "metal")),
    )

    def worker_env(self, model, env) -> dict[str, str]:
        # A missing folder fails fast: weights nobody pinned are never downloaded.
        return {"HF_HUB_OFFLINE": "1"}
