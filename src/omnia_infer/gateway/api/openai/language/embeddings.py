"""``EmbeddingsRouter``: ``POST /v1/embeddings``."""

from __future__ import annotations

import json
from typing import Union

from fastapi import APIRouter, Request, Response

from omnia_infer.client.schemas.openai.embeddings import EmbeddingList, EmbeddingRequest
from omnia_infer.gateway.pipeline.inference import InferenceService, UpstreamCall


class EmbeddingsRouter:
    def __init__(self, inference: InferenceService) -> None:
        self.inference = inference

    def router(self) -> APIRouter:
        router = APIRouter()
        router.add_api_route("/v1/embeddings", self.embed, methods=["POST"],
                             response_model=EmbeddingList)
        return router

    async def embed(self, request: Request,
                    body: EmbeddingRequest) -> Union[EmbeddingList, Response]:
        raw = await request.body()
        response = (await self.inference.call(
            "embeddings", UpstreamCall("POST", "/v1/embeddings", raw,
                                       dict(request.headers)))).response
        if response.status_code >= 400:  # the engine's refusal, as it is: it holds no vectors
            return Response(content=response.content, status_code=response.status_code,
                            media_type=response.headers.get("content-type", "") or
                            "application/json")
        from omnia_infer.client.codec import Codec

        return Codec.decode(EmbeddingList, json.loads(response.content or b"{}"))
