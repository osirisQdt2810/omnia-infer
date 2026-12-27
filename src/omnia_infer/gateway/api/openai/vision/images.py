"""``ImagesRouter``: ``POST /v1/images/generations``: a picture made from words."""

from __future__ import annotations

from typing import TYPE_CHECKING, Union

from fastapi import APIRouter, Request, Response

from omnia_infer.client.schemas.openai.images import ImageList, ImageRequest
from omnia_infer.core.home.tokens import Permission
from omnia_infer.gateway.api.endpoint import Endpoint
from omnia_infer.gateway.api.openai.passthrough import Passthrough

if TYPE_CHECKING:
    from omnia_infer.gateway.pipeline.inference import InferenceService


class ImagesRouter:
    IMAGES = Endpoint("image", "/v1/images/generations", Permission.INFER_IMAGE)
    endpoints = (IMAGES,)

    def __init__(self, inference: "InferenceService") -> None:
        self._through = Passthrough(inference)

    def router(self) -> APIRouter:
        router = APIRouter()
        router.add_api_route(self.IMAGES.path, self.generate, methods=["POST"],
                             response_model=ImageList)
        return router

    async def generate(self, request: Request, body: ImageRequest) -> Union[ImageList, Response]:
        return await self._through.read(ImageList, self.IMAGES, request, await request.body())
