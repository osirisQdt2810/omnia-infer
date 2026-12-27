"""``piper``: what the gateway knows of it."""

from __future__ import annotations

from typing import ClassVar

from omnia_infer.client.schemas.values import Mode
from omnia_infer.engines.base import register_engine
from omnia_infer.engines.builds.platforms import PlatformBuild
from omnia_infer.engines.tts.backends.piper.options import PiperOptions
from omnia_infer.engines.tts.base import TextToSpeechEngine


@register_engine("piper")
class PiperEngine(TextToSpeechEngine):
    label: ClassVar[str] = "Piper"
    worker: ClassVar[str] = "PiperSynthesizer"
    Options = PiperOptions
    formats: ClassVar[tuple[str, ...]] = ("wav",)
    builds: ClassVar[tuple[PlatformBuild, ...]] = (
        PlatformBuild.locked(Mode.CPU, "piper", download_mib=50),
    )
