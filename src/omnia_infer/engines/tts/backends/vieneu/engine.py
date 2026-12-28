"""``vieneu``: what the gateway knows of it: Vietnamese speech at 48 kHz, on any processor. A
graphics card would take PyTorch, and a short text needs none: it is spoken in under a second."""

from __future__ import annotations

from typing import ClassVar

from omnia_infer.client.schemas.values import Mode
from omnia_infer.engines.base import register_engine
from omnia_infer.engines.builds.platforms import PlatformBuild
from omnia_infer.engines.tts.backends.vieneu.options import VieneuOptions
from omnia_infer.engines.tts.base import TextToSpeechEngine


@register_engine("vieneu")
class VieneuEngine(TextToSpeechEngine):
    label: ClassVar[str] = "VieNeu-TTS"
    worker: ClassVar[str] = "VieneuSynthesizer"
    Options = VieneuOptions
    builds: ClassVar[tuple[PlatformBuild, ...]] = (
        PlatformBuild.locked(Mode.CPU, "vieneu", download_mib=100),)
