"""``ChatRouter``: ``POST /v1/chat/completions`` — validated and documented from the dataclass,
forwarded as the raw body (§2.8: ``tools``, ``response_format`` and anything else Omnia never
modelled still reach the engine)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import APIRouter, Request, Response

from omnia_infer.client.schemas.openai.chat import ChatCompletion, ChatCompletionRequest
from omnia_infer.core.home.tokens import Permission
from omnia_infer.gateway.api.endpoint import Endpoint
from omnia_infer.gateway.api.openai.passthrough import Passthrough
from omnia_infer.gateway.pipeline.forwarding.stream_relay import StreamRelay

if TYPE_CHECKING:
    from omnia_infer.gateway.pipeline.inference import InferenceService


class ChatRouter:
    CHAT = Endpoint("text", "/v1/chat/completions", Permission.INFER_TEXT)
    endpoints = (CHAT,)

    def __init__(self, inference: "InferenceService") -> None:
        self._through = Passthrough(inference)

    def router(self) -> APIRouter:
        router = APIRouter()
        router.add_api_route(self.CHAT.path, self.chat, methods=["POST"],
                             response_model=ChatCompletion, responses=StreamRelay.OPENAPI)
        return router

    async def chat(self, request: Request, body: ChatCompletionRequest) -> Response:
        return await self._through.reply(self.CHAT, request, await request.body(),
                                         streaming=body.stream)
