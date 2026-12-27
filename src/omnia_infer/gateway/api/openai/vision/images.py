"""``ImagesRouter``: ``POST /v1/images/generations``: a picture made from words."""

from __future__ import annotations

import json
from typing import Union

from fastapi import APIRouter, Request, Response

from omnia_infer.client.codec import Codec
from omnia_infer.client.schemas.openai.images import ImageList, ImageRequest
from omnia_infer.gateway.pipeline.inference import InferenceService, UpstreamCall


class ImagesRouter:
    def __init__(self, inference: InferenceService) -> None:
        self.inference = inference

    def router(self) -> APIRouter:
        router = APIRouter()
        router.add_api_route("/v1/images/generations", self.generate, methods=["POST"],
                             response_model=ImageList)
        return router

    async def generate(self, request: Request, body: ImageRequest) -> Union[ImageList, Response]:
        raw = await request.body()
        response = (await self.inference.call(
            "image", UpstreamCall("POST", "/v1/images/generations", raw,
                                  dict(request.headers)))).response
        if response.status_code >= 400:  # the engine's refusal, as it is: it holds no picture
            return Response(content=response.content, status_code=response.status_code,
                            media_type=response.headers.get("content-type", "") or
                            "application/json")
        return Codec.decode(ImageList, json.loads(response.content or b"{}"))
