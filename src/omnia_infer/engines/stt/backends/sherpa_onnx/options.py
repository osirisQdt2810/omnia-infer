"""What a sherpa-onnx model may set."""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class SherpaOnnxOptions:
    #: The weights' folder under ``<models>/stt`` (``"<id>/onnx"``), or an absolute path.
    model: str
    #: Threads for the model; 0: up to four.
    cpu_threads: int = 0
    #: The spoken language, forced ("en" for an English-only model); "" lets it be.
    language: str = ""

    def __post_init__(self) -> None:
        if not self.model:
            raise ValueError('no model to serve: set model = "<folder>"')
        if self.cpu_threads < 0:
            raise ValueError("cpu_threads must be 0 or more")
