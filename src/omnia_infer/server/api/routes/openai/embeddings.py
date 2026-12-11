"""``EmbeddingsRouter``: ``POST /v1/embeddings``."""

from __future__ import annotations

import json

from fastapi import APIRouter, Request

from omnia_infer.client.schemas.openai.embeddings import EmbeddingList, EmbeddingRequest
from omnia_infer.server.services.inference import InferenceService, UpstreamCall


class EmbeddingsRouter:
    def __init__(self, inference: InferenceService) -> None:
        self.inference = inference

    def router(self) -> APIRouter:
        router = APIRouter()
        router.add_api_route("/v1/embeddings", self.embed, methods=["POST"],
                             response_model=EmbeddingList)
        return router

    async def embed(self, request: Request, body: EmbeddingRequest) -> EmbeddingList:
        raw = await request.body()
        response = (await self.inference.call(
            "embeddings", UpstreamCall("POST", "/v1/embeddings", raw,
                                       dict(request.headers)))).response
        from omnia_infer.client.codec import Codec

        return Codec.decode(EmbeddingList, json.loads(response.content or b"{}"))
