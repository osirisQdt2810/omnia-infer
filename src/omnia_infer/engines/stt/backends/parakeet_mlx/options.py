"""What a parakeet-mlx model may set."""

from __future__ import annotations

import dataclasses

from omnia_infer.engines.stt.options import SpeechToTextOptions


@dataclasses.dataclass(frozen=True)
class ParakeetMlxOptions(SpeechToTextOptions):
    #: The most MiB MLX keeps in its buffer cache beyond what it uses.
    cache_limit_mib: int = dataclasses.field(default=256, metadata={"least": 0})
