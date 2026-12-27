"""What a Piper model may set."""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class PiperOptions:
    #: The voice's file name in the model's folder, without ``.onnx``; "" for the only one there.
    voice: str = ""
