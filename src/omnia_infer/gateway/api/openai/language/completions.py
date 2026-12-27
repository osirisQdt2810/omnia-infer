"""``CompletionsRouter``: ``POST /v1/completions`` — forwarded like chat (§2.8)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import APIRouter, Request, Response

from omnia_infer.client.schemas.openai.completions import Completion, CompletionRequest
from omnia_infer.core.home.tokens import Permission
from omnia_infer.gateway.api.endpoint import Endpoint
from omnia_infer.gateway.api.openai.passthrough import Passthrough
from omnia_infer.gateway.pipeline.forwarding.stream_relay import StreamRelay

if TYPE_CHECKING:
    from omnia_infer.gateway.pipeline.inference import InferenceService


class CompletionsRouter:
    COMPLETIONS = Endpoint("text", "/v1/completions", Permission.INFER_TEXT)
    endpoints = (COMPLETIONS,)

    def __init__(self, inference: "InferenceService") -> None:
        self._through = Passthrough(inference)

    def router(self) -> APIRouter:
        router = APIRouter()
        router.add_api_route(self.COMPLETIONS.path, self.complete, methods=["POST"],
                             response_model=Completion, responses=StreamRelay.OPENAPI)
        return router

    async def complete(self, request: Request, body: CompletionRequest) -> Response:
        return await self._through.reply(self.COMPLETIONS, request, await request.body(),
                                         streaming=body.stream)
