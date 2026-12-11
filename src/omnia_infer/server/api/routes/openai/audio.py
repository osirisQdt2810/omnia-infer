"""``AudioRouter``: ``POST /v1/audio/transcriptions``, ``/v1/audio/speech``, ``GET
/v1/audio/voices`` (an Omnia extension; OpenAI has no voice listing)."""

from __future__ import annotations

import json

from fastapi import APIRouter, Request, Response

from omnia_infer.client.codec import Codec
from omnia_infer.client.schemas.openai.speech import SpeechRequest, VoiceList
from omnia_infer.core.errors import TooLarge
from omnia_infer.server.api.policy import MAX_BODY_BYTES, CappedBody
from omnia_infer.server.services.inference import InferenceService, UpstreamCall, VoiceDirectory


class AudioRouter:
    def __init__(self, inference: InferenceService, voices: VoiceDirectory) -> None:
        self.inference = inference
        self.voices_directory = voices

    def router(self) -> APIRouter:
        router = APIRouter()
        router.add_api_route("/v1/audio/transcriptions", self.transcribe, methods=["POST"])
        router.add_api_route("/v1/audio/speech", self.speak, methods=["POST"])
        router.add_api_route("/v1/audio/voices", self.voices, methods=["GET"],
                             response_model=VoiceList)
        return router

    async def transcribe(self, request: Request) -> Response:
        body = await CappedBody().read(request)
        if body is None:
            raise TooLarge(f"the request is over {MAX_BODY_BYTES // (1024 * 1024)} MB")
        response = (await self.inference.call(
            "stt", UpstreamCall("POST", "/v1/audio/transcriptions", body,
                                dict(request.headers)))).response
        content_type = response.headers.get("content-type", "") or "application/json"
        return Response(content=response.content, status_code=response.status_code,
                        media_type=content_type)

    async def speak(self, request: Request, body: SpeechRequest) -> Response:
        raw = json.dumps(Codec.encode(body)).encode("utf-8")
        headers = {**dict(request.headers), "content-type": "application/json"}
        response = (await self.inference.call(
            "tts", UpstreamCall("POST", "/v1/audio/speech", raw, headers))).response
        content_type = response.headers.get("content-type", "") or "audio/mpeg"
        return Response(content=response.content, status_code=response.status_code,
                        media_type=content_type)

    async def voices(self, model: str = "") -> VoiceList:
        return self.voices_directory.voices(model)
