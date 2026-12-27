"""``mlx_whisper``: what the gateway knows of it: Whisper on Apple silicon's GPU (0.20, D35). On a
processor, and on every other GPU, faster-whisper runs it."""

from __future__ import annotations

from typing import ClassVar

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.devices.compatibility.environment import PlatformPattern
from omnia_infer.engines.base import register_engine
from omnia_infer.engines.builds.platforms import PlatformBuild
from omnia_infer.engines.stt.backends.mlx_whisper.options import MlxWhisperOptions
from omnia_infer.engines.stt.base import SpeechToTextEngine


@register_engine("mlx_whisper")
class MlxWhisperEngine(SpeechToTextEngine):
    label: ClassVar[str] = "mlx-whisper"
    worker: ClassVar[str] = "MlxRecogniser"
    Options = MlxWhisperOptions
    builds: ClassVar[tuple[PlatformBuild, ...]] = (
        PlatformBuild.locked(Mode.GPU, "mlx_whisper", accelerator="metal", download_mib=130,
                             pattern=PlatformPattern("macos", "arm64", "metal")),
    )

    def worker_env(self, model, env) -> dict[str, str]:
        # A missing folder fails fast: weights nobody pinned are never downloaded.
        return {"HF_HUB_OFFLINE": "1"}
