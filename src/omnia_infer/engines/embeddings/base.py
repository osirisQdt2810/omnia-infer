"""``EmbeddingEngine``: what every engine of this kind offers the gateway. Texts in, vectors out."""

from __future__ import annotations

from typing import Any, ClassVar

from omnia_infer.client.schemas.values import Kind
from omnia_infer.engines.base import Engine


class EmbeddingEngine(Engine):
    kind: ClassVar[Kind] = Kind.EMBEDDINGS
    embeddings_path: ClassVar[str] = "/v1/embeddings"

    def dimensions(self, spec: Any) -> int:
        return int(getattr(spec, "dimensions", 384))
