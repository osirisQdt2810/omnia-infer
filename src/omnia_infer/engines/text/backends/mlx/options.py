"""What an MLX model may set."""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class MlxOptions:
    #: A local path or a Hugging Face repo id.
    model: str
    #: Default cap on generated tokens when a request sets none.
    max_tokens: int = 512
