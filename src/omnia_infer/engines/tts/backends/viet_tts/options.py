"""What a viet-tts model may set."""

from __future__ import annotations

import dataclasses

from omnia_infer.engines.tts.options import TextToSpeechOptions


@dataclasses.dataclass(frozen=True)
class VietTtsOptions(TextToSpeechOptions):
    voice: str = "nu-nhe-nhang"
