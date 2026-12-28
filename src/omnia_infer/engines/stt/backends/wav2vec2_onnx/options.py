"""What a wav2vec2 model of sounds may set. Its ``model`` is the model's whole folder: the ONNX
file, the vocabulary and the G2P's dictionary inside it."""

from __future__ import annotations

import dataclasses

from omnia_infer.engines.stt.options import SpeechToTextOptions


@dataclasses.dataclass(frozen=True)
class Wav2Vec2OnnxOptions(SpeechToTextOptions):
    #: Threads for the model; 0: onnxruntime's default.
    cpu_threads: int = dataclasses.field(default=0, metadata={"least": 0})
