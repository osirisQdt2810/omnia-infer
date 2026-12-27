"""The sentence model inside its environment.

    embedder.py  Turns texts into vectors with ONNX Runtime.
    pins.py      Each model's exact files, written by a tool.
"""

from omnia_infer.engines.embeddings.backends.sentence_onnx.worker.embedder import SentenceEmbedder

__all__ = ["SentenceEmbedder"]
