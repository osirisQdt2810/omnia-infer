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
    #: ``sentence_onnx``'s locks hold the same ONNX Runtime and numpy, resolved and tested already.
    builds: ClassVar[tuple[PlatformBuild, ...]] = (
        PlatformBuild.locked(Mode.CPU, "sentence_onnx", download_mib=30),
    )
