"""``sentence_onnx``: what the gateway knows of it."""

from __future__ import annotations

from typing import ClassVar

from omnia_infer.client.schemas.values import Mode
from omnia_infer.engines.base import register_engine
from omnia_infer.engines.builds.platforms import PlatformBuild
from omnia_infer.engines.embeddings.base import EmbeddingEngine


@register_engine("sentence_onnx")
class SentenceOnnxEngine(EmbeddingEngine):
    label: ClassVar[str] = "sentence vectors"
    worker: ClassVar[str] = "SentenceEmbedder"
    builds: ClassVar[tuple[PlatformBuild, ...]] = (
        PlatformBuild.locked(Mode.CPU, "sentence_onnx", download_mib=30),
    )
