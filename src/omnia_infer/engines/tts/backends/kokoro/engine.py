"""``kokoro``: what the gateway knows of it. On Apple's GPU it measured slower than on the CPU, so
that build exists and is not offered."""

from __future__ import annotations

from typing import ClassVar

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.devices.compatibility.environment import PlatformPattern
from omnia_infer.engines.base import register_engine
from omnia_infer.engines.builds.platforms import PlatformBuild
from omnia_infer.engines.tts.backends.kokoro.options import KokoroOptions
from omnia_infer.engines.tts.base import TextToSpeechEngine

_PYTHON = ((3, 12), (3, 13))


@register_engine("kokoro")
class KokoroEngine(TextToSpeechEngine):
    label: ClassVar[str] = "Kokoro"
    worker: ClassVar[str] = "KokoroSynthesizer"
    Options = KokoroOptions
    builds: ClassVar[tuple[PlatformBuild, ...]] = (
        PlatformBuild.locked(Mode.CPU, "kokoro", python=_PYTHON, download_mib=900),
        PlatformBuild.locked(Mode.GPU, "kokoro", python=_PYTHON, download_mib=2400,
                             accelerator="cuda", pattern=PlatformPattern(accelerator="cuda")),
        PlatformBuild.locked(Mode.GPU, "kokoro", python=_PYTHON, download_mib=2400,
                             accelerator="metal", pattern=PlatformPattern(accelerator="metal"),
                             viable=False),
    )
