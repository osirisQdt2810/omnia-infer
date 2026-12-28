"""``EmbeddingsRouter``: ``POST /v1/embeddings``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Union

from fastapi import APIRouter, Request, Response

from omnia_infer.client.schemas.openai.embeddings import EmbeddingList, EmbeddingRequest
from omnia_infer.core.home.tokens import Permission
from omnia_infer.gateway.api.endpoint import Endpoint
from omnia_infer.gateway.api.openai.passthrough import Passthrough

if TYPE_CHECKING:
    from omnia_infer.gateway.pipeline.pipeline import Pipeline


class EmbeddingsRouter:
    EMBEDDINGS = Endpoint("embeddings", "/v1/embeddings", Permission.INFER_EMBEDDINGS,
                          counts_tokens=True)
    endpoints = (EMBEDDINGS,)

    def __init__(self, pipeline: "Pipeline") -> None:
        self._through = Passthrough(pipeline)

    def router(self) -> APIRouter:
        router = APIRouter()
        router.add_api_route(self.EMBEDDINGS.path, self.embed, methods=["POST"],
                             response_model=EmbeddingList)
        return router

    async def embed(self, request: Request,
                    body: EmbeddingRequest) -> Union[EmbeddingList, Response]:
        return await self._through.read(EmbeddingList, self.EMBEDDINGS, request,
                                        await request.body())
