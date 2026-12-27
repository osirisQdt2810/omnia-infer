"""What a faster-whisper model may set."""

from __future__ import annotations

import dataclasses

from omnia_infer.engines.stt.options import SpeechToTextOptions

#: What CTranslate2 takes for ``compute_type``; ``auto`` picks float16 on CUDA, int8 on a CPU.
COMPUTE_TYPES = ("auto", "int8", "int8_float16", "int8_float32", "int8_bfloat16", "float16",
                 "bfloat16", "float32", "default")


@dataclasses.dataclass(frozen=True)
class FasterWhisperOptions(SpeechToTextOptions):
    compute_type: str = "auto"
    cpu_threads: int = dataclasses.field(default=0, metadata={"least": 0})
    beam_size: int = dataclasses.field(default=5, metadata={"least": 1})

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.compute_type not in COMPUTE_TYPES:
            raise ValueError(f"compute_type must be one of {', '.join(COMPUTE_TYPES)}, not "
                             f"{self.compute_type!r}")
