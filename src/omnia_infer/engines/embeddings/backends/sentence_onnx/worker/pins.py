"""Generated from ``deploy/deps/manifest.toml`` by ``omnia-infer deps generate``: do not edit
(D39). The sentence models' files, from the weights rows that name
``engine:sentence_onnx``: the gateway's catalog fetches them (``library/install``); the worker
verifies what is on disk.

    MODEL_FILES   model id -> ``path -> (bytes, sha256)``
"""

from __future__ import annotations

MODEL_FILES: dict[str, dict[str, tuple[int, str]]] = {
    "all-minilm-l6-v2": {
        "tokenizer.json": (466247,
                           "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"),
        "onnx/model.onnx": (90405214,
                            "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452"),
    },
}
