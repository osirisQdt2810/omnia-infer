"""``silero``: what the gateway knows of it."""

from __future__ import annotations

from typing import ClassVar

from omnia_infer.client.schemas.values import Mode
from omnia_infer.engines.base import register_engine
from omnia_infer.engines.builds.platforms import PlatformBuild
from omnia_infer.engines.vad.base import VoiceActivityEngine


@register_engine("silero")
class SileroEngine(VoiceActivityEngine):
    label: ClassVar[str] = "voice activity"
    worker: ClassVar[str] = "SileroDetector"
    builds: ClassVar[tuple[PlatformBuild, ...]] = (
        PlatformBuild.locked(Mode.CPU, "silero", download_mib=30),
    )
