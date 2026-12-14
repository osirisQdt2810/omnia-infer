"""Sentence embedding: all-MiniLM-L6-v2's own ONNX export, moved byte for byte from Omnia's
``speech_server.py`` ``EMBEDDING_MODEL``."""

from __future__ import annotations

from omnia_infer.client.schemas.values import Kind, Mode
from omnia_infer.inference.catalog.entries.weights import WEIGHTS
from omnia_infer.inference.catalog.models import ModeFit, ModelSpec, ModelVariant

EMBEDDING_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        id="all-minilm-l6-v2", kind=Kind.EMBEDDINGS, name="MiniLM",
        licence="Apache-2.0", family="MiniLM",
        variants=(ModelVariant(
            engine="sentence_onnx", modes=(Mode.CPU,),
            assets=WEIGHTS["all-minilm-l6-v2/onnx"],
            fit={Mode.CPU: ModeFit(90)}),),
    ),
)
