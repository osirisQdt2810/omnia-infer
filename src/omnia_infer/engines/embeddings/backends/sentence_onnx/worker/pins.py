"""Generated from ``deploy/deps/manifest.toml`` by ``omnia-infer deps generate``: do not edit
(D39). all-MiniLM-L6-v2's pin table, from the ``all-minilm-l6-v2/onnx`` weights row:
the gateway's catalog fetches the files (``library/install``); the sentence worker verifies
what is on disk.

    EMBEDDING_MODEL_FILES   ``path -> (bytes, sha256)``, its own ONNX export
"""

from __future__ import annotations

EMBEDDING_MODEL_FILES: dict[str, tuple[int, str]] = {
    "tokenizer.json": (466247, "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"),
    "onnx/model.onnx": (90405214,
                        "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452"),
}
