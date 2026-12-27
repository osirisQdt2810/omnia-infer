"""``TextToSpeechOptions``: what a person may set for any model that speaks. An engine with options
of its own adds them."""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class TextToSpeechOptions:
    #: The voice of a request that names none; "" for a model that is one voice.
    voice: str = ""
