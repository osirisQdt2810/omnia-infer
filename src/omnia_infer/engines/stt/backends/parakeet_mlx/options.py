"""What a parakeet-mlx model may set."""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class ParakeetMlxOptions:
    #: The weights' folder under ``<models>/stt`` (``"<id>/mlx"``), or an absolute path.
    model: str
    #: The most MiB MLX keeps in its buffer cache beyond what it uses.
    cache_limit_mib: int = 256
    #: The spoken language, forced ("en" for an English-only model); "" lets it be.
    language: str = ""

    def __post_init__(self) -> None:
        if not self.model:
            raise ValueError('no model to serve: set model = "<folder>"')
        if self.cache_limit_mib < 0:
            raise ValueError("cache_limit_mib must be 0 or more")
