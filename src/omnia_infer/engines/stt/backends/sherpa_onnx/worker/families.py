"""The model families sherpa-onnx runs, a row each: a new one is a row, and its catalog entry's
``model_type``."""

from __future__ import annotations

import dataclasses
from typing import Mapping


@dataclasses.dataclass(frozen=True)
class Family:
    #: ``OfflineRecognizer``'s constructor for it.
    builder: str
    #: The constructor's keyword -> the file inside the weights' folder.
    files: Mapping[str, str]
    #: Whether it gives each token's time and probability, and so words, their timings and a
    #: confidence; else text alone.
    times_words: bool
    #: What else the constructor is told.
    arguments: Mapping[str, str] = dataclasses.field(default_factory=dict)


FAMILIES: Mapping[str, Family] = {
    # Parakeet TDT, NVIDIA's transducer.
    "nemo_transducer": Family(
        "from_transducer", {"encoder": "encoder.int8.onnx", "decoder": "decoder.int8.onnx",
                            "joiner": "joiner.int8.onnx", "tokens": "tokens.txt"},
        times_words=True, arguments={"model_type": "nemo_transducer"}),
    "moonshine": Family(
        "from_moonshine", {"preprocessor": "preprocess.onnx", "encoder": "encode.int8.onnx",
                           "uncached_decoder": "uncached_decode.int8.onnx",
                           "cached_decoder": "cached_decode.int8.onnx", "tokens": "tokens.txt"},
        times_words=False),
}
