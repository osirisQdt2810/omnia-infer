"""``SpeechRouter``: ``POST /v1/audio/speech``: a text spoken; the reply is the sound itself."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, ClassVar

from fastapi import APIRouter, Request, Response

from omnia_infer.client.codec import Codec
from omnia_infer.client.schemas.openai.speech import SpeechRequest
from omnia_infer.core.home.tokens import Permission
from omnia_infer.gateway.api.endpoint import Endpoint
from omnia_infer.gateway.api.openai.passthrough import Passthrough

if TYPE_CHECKING:
    from omnia_infer.gateway.pipeline.inference import InferenceService


class SpeechRouter:
    SPEECH = Endpoint("tts", "/v1/audio/speech", Permission.INFER_AUDIO)
    endpoints = (SPEECH,)

    SPEECH_REPLY: ClassVar[dict] = {200: {"description": "The spoken audio", "content": {
        "audio/*": {"schema": {"type": "string", "format": "binary"}}}}}

    def __init__(self, inference: "InferenceService") -> None:
        self._through = Passthrough(inference)

    def router(self) -> APIRouter:
        router = APIRouter()
        router.add_api_route(self.SPEECH.path, self.speak, methods=["POST"],
                             response_class=Response, responses=self.SPEECH_REPLY)
        return router

    async def speak(self, request: Request, body: SpeechRequest) -> Response:
        raw = json.dumps(Codec.encode(body)).encode("utf-8")
        return await self._through.reply(self.SPEECH, request, raw, untyped="audio/mpeg")
