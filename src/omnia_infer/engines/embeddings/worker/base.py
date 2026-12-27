"""What an embedding engine implements: load one model, then turn texts into vectors."""

from __future__ import annotations

import abc
from typing import ClassVar

from omnia_infer.engines.worker.base import EngineWorker
from omnia_infer.engines.worker.server import Front


class Embedder(EngineWorker):
    title: ClassVar[str] = "omnia-infer: embeddings"

    @abc.abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """One vector a text, in their order; none for no text.

        Raises:
            RequestError: more texts than it takes at once.
        """

    def front(self) -> Front:
        from omnia_infer.engines.embeddings.worker.front import EmbeddingsFront

        return EmbeddingsFront(self)
