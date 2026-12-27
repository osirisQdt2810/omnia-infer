"""What a faster-whisper model may set."""

from __future__ import annotations

import dataclasses

#: What CTranslate2 takes for ``compute_type``; ``auto`` picks float16 on CUDA, int8 on a CPU.
COMPUTE_TYPES = ("auto", "int8", "int8_float16", "int8_float32", "int8_bfloat16", "float16",
                 "bfloat16", "float32", "default")


@dataclasses.dataclass(frozen=True)
class FasterWhisperOptions:
    #: The model's folder name under the model cache, or an absolute path.
    model: str
    compute_type: str = "auto"
    cpu_threads: int = 0
    beam_size: int = 5
    #: The spoken language, forced (an English-only model whose id has no ``.en``, such as
    #: Distil-Whisper large-v3); "" lets the request say, or the model detect it.
    language: str = ""

    def __post_init__(self) -> None:
        if not self.model:
            raise ValueError('no model to serve: set model = "<folder>"')
        if self.compute_type not in COMPUTE_TYPES:
            raise ValueError(f"compute_type must be one of {', '.join(COMPUTE_TYPES)}, not "
                             f"{self.compute_type!r}")
        if self.cpu_threads < 0 or self.beam_size < 1:
            raise ValueError("cpu_threads must be 0 or more and beam_size 1 or more")
