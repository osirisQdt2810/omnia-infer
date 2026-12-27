"""``SpeechRouter``: ``POST /v1/audio/speech``: a text spoken; the reply is the sound itself."""

from __future__ import annotations

import json
from typing import ClassVar

from fastapi import APIRouter, Request, Response

from omnia_infer.client.codec import Codec
from omnia_infer.client.schemas.openai.speech import SpeechRequest
from omnia_infer.gateway.pipeline.inference import InferenceService, UpstreamCall


class SpeechRouter:
    SPEECH_REPLY: ClassVar[dict] = {200: {"description": "The spoken audio", "content": {
        "audio/*": {"schema": {"type": "string", "format": "binary"}}}}}

    def __init__(self, inference: InferenceService) -> None:
        self.inference = inference

    def router(self) -> APIRouter:
        router = APIRouter()
        router.add_api_route("/v1/audio/speech", self.speak, methods=["POST"],
                             response_class=Response, responses=self.SPEECH_REPLY)
        return router

    async def speak(self, request: Request, body: SpeechRequest) -> Response:
        raw = json.dumps(Codec.encode(body)).encode("utf-8")
        headers = {**dict(request.headers), "content-type": "application/json"}
        response = (await self.inference.call(
            "tts", UpstreamCall("POST", "/v1/audio/speech", raw, headers))).response
        content_type = response.headers.get("content-type", "") or "audio/mpeg"
        return Response(content=response.content, status_code=response.status_code,
                        media_type=content_type)
