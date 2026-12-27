"""What a NeMo model may set."""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class NemoOptions:
    #: The weights' folder under ``<models>/stt`` (``"<id>/nemo"``), or an absolute path.
    model: str
    #: The spoken language, forced ("en" for an English-only model); "" lets it be.
    language: str = ""

    def __post_init__(self) -> None:
        if not self.model:
            raise ValueError('no model to serve: set model = "<folder>"')
