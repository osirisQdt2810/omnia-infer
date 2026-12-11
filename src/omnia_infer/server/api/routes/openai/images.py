"""``ImagesRouter``: ``POST /v1/images/generations``."""

from __future__ import annotations

import json

from fastapi import APIRouter, Request

from omnia_infer.client.codec import Codec
from omnia_infer.client.schemas.openai.images import ImageList, ImageRequest
from omnia_infer.server.services.inference import InferenceService, UpstreamCall


class ImagesRouter:
    def __init__(self, inference: InferenceService) -> None:
        self.inference = inference

    def router(self) -> APIRouter:
        router = APIRouter()
        router.add_api_route("/v1/images/generations", self.generate, methods=["POST"],
                             response_model=ImageList)
        return router

    async def generate(self, request: Request, body: ImageRequest) -> ImageList:
        raw = await request.body()
        response = (await self.inference.call(
            "image", UpstreamCall("POST", "/v1/images/generations", raw,
                                  dict(request.headers)))).response
        return Codec.decode(ImageList, json.loads(response.content or b"{}"))
