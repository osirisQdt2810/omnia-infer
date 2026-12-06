"""``EmbeddingEngine``: the kind base every sentence-embedding engine shares."""

from __future__ import annotations

from typing import Any, ClassVar

from omnia_infer_client.schemas.common import Kind

from omnia_infer.engines.engine import Engine


class EmbeddingEngine(Engine):
    kind: ClassVar[Kind] = Kind.EMBEDDINGS
    embeddings_path: ClassVar[str] = "/v1/embeddings"

    def dimensions(self, spec: Any) -> int:
        return int(getattr(spec, "dimensions", 384))
