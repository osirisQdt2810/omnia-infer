"""``ChatRouter``: ``POST /v1/chat/completions`` — validated and documented from the dataclass,
forwarded as the raw body (§2.8: ``tools``, ``response_format`` and anything else Omnia never
modelled still reach the engine)."""

from __future__ import annotations

from fastapi import APIRouter, Request, Response
from fastapi.responses import StreamingResponse

from omnia_infer.client.schemas.openai.chat import ChatCompletion, ChatCompletionRequest
from omnia_infer.gateway.pipeline.forwarding.stream_relay import StreamRelay
from omnia_infer.gateway.pipeline.inference import InferenceService, UpstreamCall


class ChatRouter:
    def __init__(self, inference: InferenceService) -> None:
        self.inference = inference

    def router(self) -> APIRouter:
        router = APIRouter()
        router.add_api_route("/v1/chat/completions", self.chat, methods=["POST"],
                             response_model=ChatCompletion, responses=StreamRelay.OPENAPI)
        return router

    async def chat(self, request: Request, body: ChatCompletionRequest) -> Response:
        raw = await request.body()
        forwarded = await self.inference.call(
            "text", UpstreamCall("POST", "/v1/chat/completions", raw, dict(request.headers),
                                 streaming=body.stream))
        response = forwarded.response
        content_type = response.headers.get("content-type", "")
        if "text/event-stream" in content_type:
            return StreamingResponse(StreamRelay.chunks(forwarded),
                                     status_code=response.status_code, media_type=content_type)
        return Response(content=response.content, status_code=response.status_code,
                        media_type=content_type or "application/json")
