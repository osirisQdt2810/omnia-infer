"""``LiveAudioRouter``: the two WebSockets, each handshake checked by ``SocketGuard`` and each
socket served by an :class:`~omnia_infer.gateway.live.audio_socket.AudioSocket`:
``/v1/audio/stream`` (1.5, D50), a live transcription, and ``/v1/audio/activity`` (1.7, D52),
where a live recording is speech."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import APIRouter, WebSocket

from omnia_infer.client.schemas.openai.transcription import ActivityStart, StreamStart
from omnia_infer.core.home.tokens import Permission
from omnia_infer.gateway.api.endpoint import Endpoint
from omnia_infer.gateway.live.audio_socket import AudioSocket
from omnia_infer.gateway.live.streams.activity.stream import ActivityStreamSession
from omnia_infer.gateway.live.streams.transcript.stream import TranscriptStreamSession

if TYPE_CHECKING:
    from omnia_infer.gateway.pipeline.inference import InferenceService


class LiveAudioRouter:
    STREAM = Endpoint(TranscriptStreamSession.kind, "/v1/audio/stream", Permission.INFER_AUDIO,
                      "WEBSOCKET")
    ACTIVITY = Endpoint(ActivityStreamSession.kind, "/v1/audio/activity", Permission.INFER_AUDIO,
                        "WEBSOCKET")
    endpoints = (STREAM, ACTIVITY)

    def __init__(self, inference: "InferenceService") -> None:
        self._inference = inference

    def router(self) -> APIRouter:
        router = APIRouter()
        router.add_api_websocket_route(self.STREAM.path, self.stream)
        router.add_api_websocket_route(self.ACTIVITY.path, self.activity)
        return router

    async def stream(self, websocket: WebSocket) -> None:
        """A live transcription (1.5, D50): audio in, ``ready``, ``partial`` and ``endpoint``
        out, ``finish`` answered with the ``final``."""
        await AudioSocket(websocket, StreamStart, "a live transcription", lambda start, headers:
                          TranscriptStreamSession(self._inference, start, headers)).serve()

    async def activity(self, websocket: WebSocket) -> None:
        """Where a live recording is speech (1.7, D52): audio in, ``ready`` and ``activity``
        out."""
        await AudioSocket(websocket, ActivityStart, "a voice-activity stream",
                          lambda start, headers: ActivityStreamSession(
                              self._inference, start, headers)).serve()
