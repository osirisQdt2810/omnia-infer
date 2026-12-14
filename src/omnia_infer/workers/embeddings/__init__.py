"""The sentence-embedding worker (all-MiniLM-L6-v2 on ONNX Runtime), run by
``python -m omnia_infer.workers.embeddings``.

    __main__.py   the process entry point: ``app.main()``
    app.py        EmbeddingsApp, main(): the ``POST /v1/embeddings`` front
    sentence.py   SentenceWorker: tokenise, run, mean-pool, L2-normalise
    pins.py       the model's pinned files (generated from the manifest, D39)
"""

from omnia_infer.workers.embeddings.app import EmbeddingsApp, main
from omnia_infer.workers.embeddings.sentence import RequestError, SentenceWorker

__all__ = ["EmbeddingsApp", "RequestError", "SentenceWorker", "main"]
