"""Sentence vectors: all-MiniLM-L6-v2's own ONNX export, moved byte for byte from Omnia's
``speech_server.py`` ``EMBEDDING_MODEL``."""

from __future__ import annotations

from omnia_infer_client.schemas.common import Kind, Mode

from omnia_infer.catalog.model_spec import ModelSpec
from omnia_infer.catalog.model_variant import ModeFit, ModelVariant
from omnia_infer.catalog.pinned_asset import PinnedAsset

EMBEDDING_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        id="all-minilm-l6-v2", kind=Kind.EMBEDDINGS, name="Sentence vectors (MiniLM)",
        licence="Apache-2.0",
        variants=(ModelVariant(
            engine="sentence_onnx", modes=(Mode.CPU,),
            assets=(
                PinnedAsset.huggingface("sentence-transformers/all-MiniLM-L6-v2",
                                        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
                                        "tokenizer.json", 466247,
                                        "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f4"
                                        "11572037"),
                PinnedAsset.huggingface("sentence-transformers/all-MiniLM-L6-v2",
                                        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
                                        "onnx/model.onnx", 90405214,
                                        "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524"
                                        "616046452"),
            ),
            fit={Mode.CPU: ModeFit(90)}),),
    ),
)
