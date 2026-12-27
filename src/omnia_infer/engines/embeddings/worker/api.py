"""``EmbeddingsApi``: ``POST /v1/embeddings``, the same for every engine that turns texts into
vectors."""

from __future__ import annotations

from typing import Mapping

from omnia_infer.engines.embeddings.worker.base import Embedder
from omnia_infer.engines.worker.server import Reply, RequestError, WorkerApi, as_json


class EmbeddingsApi(WorkerApi):
    worker: Embedder

    def routes(self):
        return {"POST /v1/embeddings": self.embeddings}

    def embeddings(self, _headers: Mapping[str, str], body: bytes) -> Reply:
        texts = self.json_object(body).get("input")
        if isinstance(texts, str):
            texts = [texts]
        if not isinstance(texts, list) or not all(isinstance(text, str) for text in texts):
            raise RequestError("input must be a string or a list of strings")
        return as_json({"object": "list", "model": self.worker.model_id, "data": [
            {"index": index, "embedding": vector, "object": "embedding"}
            for index, vector in enumerate(self.worker.embed(texts))]})
