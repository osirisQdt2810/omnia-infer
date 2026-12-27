"""What a Kokoro model may set."""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class KokoroOptions:
    #: The voice of a request that names none.
    voice: str = "af_heart"
    #: The accent's code; "" for the voice's own first letter.
    lang_code: str = ""
