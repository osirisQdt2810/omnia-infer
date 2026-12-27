"""``SpeechToTextOptions``: what a person may set for any model that turns speech into text. An
engine with options of its own adds them."""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class SpeechToTextOptions:
    #: The weights' folder under ``<models>/stt`` (``"<id>/<format>"``), or an absolute path.
    model: str
    #: The spoken language, forced (an English-only model whose id has no ``.en``, such as
    #: Distil-Whisper large-v3); "" lets the request say, or the model detect it.
    language: str = ""

    def __post_init__(self) -> None:
        if not self.model:
            raise ValueError('no model to serve: set model = "<folder>"')
