"""``viet_tts``: what the gateway knows of it."""

from __future__ import annotations

from typing import ClassVar

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.devices.compatibility.environment import PlatformPattern
from omnia_infer.engines.base import register_engine
from omnia_infer.engines.builds.platforms import PlatformBuild
from omnia_infer.engines.tts.backends.viet_tts.options import VietTtsOptions
from omnia_infer.engines.tts.base import TextToSpeechEngine


@register_engine("viet_tts")
class VietTtsEngine(TextToSpeechEngine):
    label: ClassVar[str] = "VietTTS"
    worker: ClassVar[str] = "VietTtsSynthesizer"
    Options = VietTtsOptions
    knows_the_hub: ClassVar[bool] = True
    builds: ClassVar[tuple[PlatformBuild, ...]] = (
        PlatformBuild.locked(Mode.CPU, "viet_tts", python=((3, 10),), download_mib=2000),
        PlatformBuild.locked(Mode.GPU, "viet_tts", python=((3, 10),), download_mib=2800,
                             accelerator="cuda", pattern=PlatformPattern(accelerator="cuda")),
    )
