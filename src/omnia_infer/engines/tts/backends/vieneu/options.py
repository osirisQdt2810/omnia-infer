"""``VieneuOptions``: what a person may set for a model of this engine."""

from __future__ import annotations

import dataclasses

from omnia_infer.engines.tts.options import TextToSpeechOptions


@dataclasses.dataclass(frozen=True)
class VieneuOptions(TextToSpeechOptions):
    voice: str = "pham-tuyen"
