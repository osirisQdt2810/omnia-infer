"""``OcrRouter``: ``POST /v1/ocr`` (1.6, D51: an Omnia extension): the text read off a picture, a
multipart form like a transcription's, forwarded whole to a model of kind ``ocr``."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from fastapi import APIRouter, Request, Response

from omnia_infer.core.home.tokens import Permission
from omnia_infer.gateway.api.endpoint import Endpoint
from omnia_infer.gateway.api.openai.passthrough import Passthrough

if TYPE_CHECKING:
    from omnia_infer.gateway.pipeline.inference import InferenceService

_BOX = {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4}


class OcrRouter:
    OCR = Endpoint("ocr", "/v1/ocr", Permission.INFER_OCR)
    endpoints = (OCR,)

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

    def __init__(self, inference: "InferenceService") -> None:
        self._through = Passthrough(inference)

    def router(self) -> APIRouter:
        router = APIRouter()
        router.add_api_route(self.OCR.path, self.ocr, methods=["POST"],
                             openapi_extra=self.OCR_BODY, responses=self.OCR_REPLY)
        return router

    async def ocr(self, request: Request) -> Response:
        return await self._through.reply(self.OCR, request, await self._through.form(request))
