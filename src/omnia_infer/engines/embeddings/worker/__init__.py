"""The sentence-embedding worker (all-MiniLM-L6-v2 on ONNX Runtime), run by
``python -m omnia_infer.engines.embeddings.worker``.

    __main__.py   the process entry point: ``app.main()``
    app.py        EmbeddingsApp, main(): the ``POST /v1/embeddings`` front
    sentence.py   SentenceWorker: tokenise, run, mean-pool, L2-normalise
    pins.py       the model's pinned files (generated from the manifest, D39)
"""

from omnia_infer.engines.embeddings.sentence_onnx.worker.sentence import (
    RequestError,
    SentenceWorker,
)
from omnia_infer.engines.embeddings.worker.app import EmbeddingsApp, main

__all__ = ["EmbeddingsApp", "RequestError", "SentenceWorker", "main"]
