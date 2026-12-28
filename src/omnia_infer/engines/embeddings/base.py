"""``EmbeddingEngine``: what every engine of this kind offers the gateway. Texts in, vectors out."""

from __future__ import annotations

from typing import ClassVar

from omnia_infer.client.schemas.values import Kind
from omnia_infer.engines.base import WorkerEngine


class EmbeddingEngine(WorkerEngine):
    """Texts in, vectors out."""

    kind: ClassVar[Kind] = Kind.EMBEDDINGS
