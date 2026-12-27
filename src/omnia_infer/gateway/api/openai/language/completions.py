"""``CompletionsRouter``: ``POST /v1/completions`` — forwarded like chat (§2.8)."""

from __future__ import annotations

from fastapi import APIRouter, Request, Response
from fastapi.responses import StreamingResponse

from omnia_infer.client.schemas.openai.completions import Completion, CompletionRequest
from omnia_infer.gateway.pipeline.forwarding.stream_relay import StreamRelay
from omnia_infer.gateway.pipeline.inference import InferenceService, UpstreamCall


class CompletionsRouter:
    def __init__(self, inference: InferenceService) -> None:
        self.inference = inference

    def router(self) -> APIRouter:
        router = APIRouter()
        router.add_api_route("/v1/completions", self.complete, methods=["POST"],
                             response_model=Completion, responses=StreamRelay.OPENAPI)
        return router

    async def complete(self, request: Request, body: CompletionRequest) -> Response:
        raw = await request.body()
        forwarded = await self.inference.call(
            "text", UpstreamCall("POST", "/v1/completions", raw, dict(request.headers),
                                 streaming=body.stream))
        response = forwarded.response
        content_type = response.headers.get("content-type", "")
        if "text/event-stream" in content_type:
            return StreamingResponse(StreamRelay.chunks(forwarded),
                                     status_code=response.status_code, media_type=content_type)
        return Response(content=response.content, status_code=response.status_code,
                        media_type=content_type or "application/json")
