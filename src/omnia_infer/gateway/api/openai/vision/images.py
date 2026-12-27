"""``ImagesRouter``: ``POST /v1/images/generations`` (a picture made) and ``POST /v1/ocr`` (text
read off one, 1.6, D51: an Omnia extension, a multipart form like a transcription's,
forwarded whole to a model of kind ``ocr``)."""

from __future__ import annotations

import json
from typing import ClassVar, Union

from fastapi import APIRouter, Request, Response

from omnia_infer.client.codec import Codec
from omnia_infer.client.schemas.openai.images import ImageList, ImageRequest
from omnia_infer.core.errors import TooLarge
from omnia_infer.gateway.api.policy import MAX_BODY_BYTES, CappedBody
from omnia_infer.gateway.pipeline.inference import InferenceService, UpstreamCall

_BOX = {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4}


class ImagesRouter:
    #: What OpenAPI says of ``POST /v1/ocr``'s body and reply, which FastAPI cannot see (the
    #: form is forwarded as it came).
    OCR_BODY: ClassVar[dict] = {"requestBody": {"required": True, "content": {
        "multipart/form-data": {"schema": {"type": "object", "required": ["file"], "properties": {
            "file": {"type": "string", "format": "binary"}, "model": {"type": "string"},
            "language": {"type": "string"}, "page": {"type": "integer", "minimum": 0},
            "dpi": {"type": "integer", "minimum": 72, "maximum": 600}}}}}}}
    OCR_REPLY: ClassVar[dict] = {200: {"description": "The page's text and layout", "content": {
        "application/json": {"schema": {"type": "object", "required": ["text", "blocks"],
                                        "properties": {
            "object": {"type": "string"}, "model": {"type": "string"},
            "reader": {"type": "string"}, "language": {"type": "string"},
            "page": {"type": "integer"}, "pages": {"type": "integer"},
            "dpi": {"type": "integer"}, "width": {"type": "integer"},
            "height": {"type": "integer"}, "text": {"type": "string"},
            "blocks": {"type": "array", "items": {"type": "object", "properties": {
                "bbox": _BOX, "confidence": {"type": "number"},
                "lines": {"type": "array", "items": {"type": "object", "properties": {
                    "text": {"type": "string"}, "bbox": _BOX, "confidence": {"type": "number"},
                    "words": {"type": "array", "items": {"type": "object", "properties": {
                        "text": {"type": "string"}, "bbox": _BOX,
                        "confidence": {"type": "number"}}}}}}}}}}}}}}}}

    def __init__(self, inference: InferenceService) -> None:
        self.inference = inference

    def router(self) -> APIRouter:
        router = APIRouter()
        router.add_api_route("/v1/images/generations", self.generate, methods=["POST"],
                             response_model=ImageList)
        router.add_api_route("/v1/ocr", self.ocr, methods=["POST"],
                             openapi_extra=self.OCR_BODY, responses=self.OCR_REPLY)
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

    async def ocr(self, request: Request) -> Response:
        body = await CappedBody().read(request)
        if body is None:
            raise TooLarge(f"the request is over {MAX_BODY_BYTES // (1024 * 1024)} MB")
        response = (await self.inference.call(
            "ocr", UpstreamCall("POST", "/v1/ocr", body, dict(request.headers)))).response
        return Response(content=response.content, status_code=response.status_code,
                        media_type=response.headers.get("content-type", "") or
                        "application/json")
