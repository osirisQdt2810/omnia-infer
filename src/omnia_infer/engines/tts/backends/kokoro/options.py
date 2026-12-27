"""What a Kokoro model may set."""

from __future__ import annotations

import dataclasses

from omnia_infer.engines.tts.options import TextToSpeechOptions


@dataclasses.dataclass(frozen=True)
class KokoroOptions(TextToSpeechOptions):
    voice: str = "af_heart"
    #: The accent's code; "" for the voice's own first letter.
    lang_code: str = ""
