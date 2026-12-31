"""What a TinyASR model may set."""

from __future__ import annotations

import dataclasses

from omnia_infer.engines.stt.options import SpeechToTextOptions


@dataclasses.dataclass(frozen=True)
class TinyAsrOptions(SpeechToTextOptions):
    #: Threads for the model; 0: up to four.
    cpu_threads: int = dataclasses.field(default=0, metadata={"least": 0})
