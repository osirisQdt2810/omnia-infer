"""``viet_tts``: what the gateway knows of it."""

from __future__ import annotations

import dataclasses
from typing import ClassVar

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.contracts.engine.launch import WorkerLaunch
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
    builds: ClassVar[tuple[PlatformBuild, ...]] = (
        PlatformBuild.locked(Mode.CPU, "viet_tts", python=((3, 10),), download_mib=2000),
        PlatformBuild.locked(Mode.GPU, "viet_tts", python=((3, 10),), download_mib=2800,
                             accelerator="cuda", pattern=PlatformPattern(accelerator="cuda")),
    )

    def launch(self, model, device, env, port) -> WorkerLaunch:
        # The weights are pinned and fetched already: the package's own download must not run.
        return dataclasses.replace(super().launch(model, device, env, port), env={
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
