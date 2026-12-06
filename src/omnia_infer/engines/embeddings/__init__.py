"""Embedding engines: sentence vectors for Voice Answer's meaning check.

    base.py           EmbeddingEngine: the kind base (embeddings path, dimensions)
    sentence_onnx.py  SentenceOnnxEngine: all-MiniLM-L6-v2 on ONNX Runtime, CPU only
"""

from omnia_infer.engines.embeddings import sentence_onnx  # noqa: F401 - registers the engine
from omnia_infer.engines.embeddings.base import EmbeddingEngine

__all__ = ["EmbeddingEngine"]
