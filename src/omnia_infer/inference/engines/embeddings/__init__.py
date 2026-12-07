"""Embedding engines: sentence vectors for Voice Answer's meaning check.

    sentence_onnx.py  SentenceOnnxEngine: all-MiniLM-L6-v2 on ONNX Runtime, CPU only
"""

from omnia_infer.inference.engines.embeddings.sentence_onnx import SentenceOnnxEngine

__all__ = ["SentenceOnnxEngine"]
