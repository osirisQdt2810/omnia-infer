"""``AudioRouter``: ``POST /v1/audio/transcriptions``, ``/v1/audio/speech``, ``GET
/v1/audio/voices`` (an Omnia extension; OpenAI has no voice listing), and two more Omnia
extensions (1.3): ``POST /v1/audio/score`` (candidate transcripts scored against one clip, by a
model with the ``score`` capability) and ``GET /v1/audio/neighbours`` (the words that sound like
a word, from the gateway's own table); and ``WebSocket /v1/audio/stream`` (1.5, D50), a live
transcription (its handshake checked by ``SocketGuard``; the session itself is
:class:`~omnia_infer.server.services.speech.TranscriptStreamSession`'s)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from typing import TYPE_CHECKING, ClassVar, Optional

from fastapi import APIRouter, Request, Response, WebSocket, WebSocketDisconnect

from omnia_infer.client.codec import Codec, CodecError
from omnia_infer.client.errors import ErrorCode, ErrorDetail
from omnia_infer.client.schemas.openai.speech import SpeechRequest, VoiceList
from omnia_infer.client.schemas.openai.transcription import (
    SoundAlikes,
    StreamEvent,
    StreamEventType,
    StreamStart,
)
from omnia_infer.core.errors import InferFailure, TooLarge
from omnia_infer.server.api.policy import MAX_BODY_BYTES, CappedBody
from omnia_infer.server.services.inference import InferenceService, UpstreamCall, VoiceDirectory
from omnia_infer.server.services.speech import TranscriptStreamSession

_LOG = logging.getLogger(__name__)

if TYPE_CHECKING:
    from omnia_infer.server.services.speech.sound_alikes import SoundAlikeTable


class AudioRouter:
    #: What OpenAPI says of the bodies FastAPI cannot see (1.0): a transcription is sent as a
    #: multipart form and answers JSON (``text`` always; ``segments`` and ``words`` for
    #: ``verbose_json``) or plain text (``response_format=text``); speech answers in audio.
    #: 1.2 (D46) adds ``prompt`` and ``reference_text`` to the form, and a phoneme model's
    #: ``phoneme_inventory``, ``reference_phonemes``, ``reference_inventory`` and ``phonemes``.
    TRANSCRIPTION_BODY: ClassVar[dict] = {"requestBody": {"required": True, "content": {
        "multipart/form-data": {"schema": {"type": "object", "required": ["file"], "properties": {
            "file": {"type": "string", "format": "binary"}, "model": {"type": "string"},
            "language": {"type": "string"}, "response_format": {"type": "string"},
            "prompt": {"type": "string"},
            "reference_text": {"type": "string", "maxLength": 1000}}}}}}}
    TRANSCRIPTION_REPLY: ClassVar[dict] = {200: {"description": "The transcript", "content": {
        "application/json": {"schema": {"type": "object", "required": ["text"], "properties": {
            "text": {"type": "string"}, "language": {"type": "string"},
            "confidence": {"anyOf": [{"type": "number"}, {"type": "null"}]},
            "model": {"type": "string"},
            "duration": {"anyOf": [{"type": "number"}, {"type": "null"}]},
            "task": {"type": "string"},
            "segments": {"type": "array", "items": {"type": "object"}},
            "words": {"type": "array", "items": {"type": "object"}},
            "phoneme_inventory": {"type": "string"},
            "reference_inventory": {"type": "string"},
            "reference_phonemes": {"type": "array", "items": {"type": "object"}},
            "phonemes": {"type": "array", "items": {"type": "object"}}}}},
        "text/plain": {"schema": {"type": "string"}}}}}
    #: 1.3: ``POST /v1/audio/score``, a multipart form like a transcription's, with one
    #: ``candidates`` field per transcript to score (at most 16); each answered with its mean
    #: log-probability per token, teacher-forced on the clip (at most 30 s). 1.4 (D49): a
    #: phoneme model answers per phoneme, force-aligned, each row's ``phonemes`` the ones scored,
    #: with ``heard`` (what it heard) and ``phoneme_inventory``.
    SCORE_BODY: ClassVar[dict] = {"requestBody": {"required": True, "content": {
        "multipart/form-data": {"schema": {
            "type": "object", "required": ["file", "candidates"], "properties": {
                "file": {"type": "string", "format": "binary"}, "model": {"type": "string"},
                "language": {"type": "string"},
                "candidates": {"type": "array", "maxItems": 16,
                               "items": {"type": "string", "maxLength": 1000}}}}}}}}
    SCORE_REPLY: ClassVar[dict] = {200: {"description": "Each candidate's score", "content": {
        "application/json": {"schema": {"type": "object", "required": ["scores"], "properties": {
            "model": {"type": "string"}, "language": {"type": "string"},
            "duration": {"anyOf": [{"type": "number"}, {"type": "null"}]},
            "phoneme_inventory": {"type": "string"}, "heard": {"type": "string"},
            "scores": {"type": "array", "items": {
                "type": "object", "required": ["text", "logprob", "tokens"], "properties": {
                    "text": {"type": "string"}, "logprob": {"type": "number"},
                    "tokens": {"type": "integer"},
                    "phonemes": {"type": "array", "items": {"type": "string"}}}}}}}}}}}
    SPEECH_REPLY: ClassVar[dict] = {200: {"description": "The spoken audio", "content": {
        "audio/*": {"schema": {"type": "string", "format": "binary"}}}}}

    def __init__(self, inference: InferenceService, voices: VoiceDirectory,
                 sound_alikes: Optional["SoundAlikeTable"] = None) -> None:
        self.inference = inference
        self.voices_directory = voices
        self.sound_alikes = sound_alikes

    def router(self) -> APIRouter:
        router = APIRouter()
        router.add_api_route("/v1/audio/transcriptions", self.transcribe, methods=["POST"],
                             openapi_extra=self.TRANSCRIPTION_BODY,
                             responses=self.TRANSCRIPTION_REPLY)
        router.add_api_route("/v1/audio/score", self.score, methods=["POST"],
                             openapi_extra=self.SCORE_BODY, responses=self.SCORE_REPLY)
        router.add_api_route("/v1/audio/speech", self.speak, methods=["POST"],
                             response_class=Response, responses=self.SPEECH_REPLY)
        router.add_api_route("/v1/audio/voices", self.voices, methods=["GET"],
                             response_model=VoiceList)
        router.add_api_route("/v1/audio/neighbours", self.neighbours, methods=["GET"],
                             response_model=SoundAlikes)
        router.add_api_websocket_route("/v1/audio/stream", self.stream)
        return router

    async def transcribe(self, request: Request) -> Response:
        return await self._speech_form(request, "/v1/audio/transcriptions")

    async def score(self, request: Request) -> Response:
        """A Whisper model's scores of candidate transcripts (1.3), or a phoneme model's by
        their phonemes (1.4, D49); a model without the ``score`` capability answers 400."""
        return await self._speech_form(request, "/v1/audio/score")

    async def _speech_form(self, request: Request, path: str) -> Response:
        """A speech model's multipart request at ``path``, forwarded whole."""
        body = await CappedBody().read(request)
        if body is None:
            raise TooLarge(f"the request is over {MAX_BODY_BYTES // (1024 * 1024)} MB")
        response = (await self.inference.call(
            "stt", UpstreamCall("POST", path, body, dict(request.headers)))).response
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

    async def neighbours(self, word: str, limit: int = 3, language: str = "en") -> SoundAlikes:
        """The words that sound like ``word`` (at most ``limit``, up to 8), most alike and most
        common first; none for a word the table does not hold, or a language other than
        English."""
        if self.sound_alikes is None:
            return SoundAlikes(word=word, language=language)
        return self.sound_alikes.neighbours(word, limit, language)

    async def stream(self, websocket: WebSocket) -> None:
        """A live transcription (1.5, D50): the start frame, then audio and events both ways
        until ``finish`` (the final, then the close), ``cancel`` or the client going.

        Two tasks: this one reads the client's frames and keeps the audio; the feeder sends it
        to the model a feed at a time and writes every event back, so a slow model never stops
        the audio being read (it gets more at once next time). A refusal is one ``error``
        event, then the close.
        """
        await websocket.accept()
        session: Optional[TranscriptStreamSession] = None
        wake = asyncio.Event()
        state = {"finish": False, "gone": False}
        feeder: Optional[asyncio.Task] = None
        try:
            start = self._start(await websocket.receive_text())
            session = TranscriptStreamSession(self.inference, start, dict(websocket.headers))
            await self._send(websocket, await session.open())
            feeder = asyncio.create_task(self._feed(websocket, session, wake, state))
            while not state["finish"]:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    state["gone"] = True
                elif message.get("bytes") is not None:
                    session.add_audio(message["bytes"])
                elif message.get("text") is not None:
                    kind = self._control(message["text"])
                    state["finish"] = kind == "finish"
                    state["gone"] = kind == "cancel"
                if state["gone"]:
                    break
                wake.set()
            wake.set()
            await feeder
        except WebSocketDisconnect:
            state["gone"] = True
        except InferFailure as failure:
            await self._refuse(websocket, failure.code, failure.message, **failure.extra)
        finally:
            if feeder is not None and not feeder.done():
                state["gone"] = True
                feeder.cancel()
                await asyncio.gather(feeder, return_exceptions=True)
            if session is not None and state["gone"]:
                await session.cancel()
            await self._close(websocket)

    async def _feed(self, websocket: WebSocket, session: TranscriptStreamSession,
                    wake: asyncio.Event, state: dict) -> None:
        """The feeder: a feed whenever enough audio waits, the final after ``finish``."""
        try:
            while not state["gone"]:
                await wake.wait()
                wake.clear()
                if state["gone"]:
                    return
                if state["finish"]:
                    for event in await session.finish():
                        await self._send(websocket, event)
                    return
                if session.due:
                    for event in await session.feed():
                        await self._send(websocket, event)
        except InferFailure as failure:
            state["gone"] = True
            await self._refuse(websocket, failure.code, failure.message, **failure.extra)
            await self._close(websocket)
        except (WebSocketDisconnect, RuntimeError):
            state["gone"] = True

    @staticmethod
    def _start(text: str) -> StreamStart:
        """The first frame as a start.

        Raises:
            BadRequest: it is not one.
        """
        from omnia_infer.core.errors import BadRequest

        try:
            data = json.loads(text)
            start = Codec.decode(StreamStart, data) if isinstance(data, dict) else None
        except (ValueError, CodecError, TypeError):
            start = None
        if start is None or start.type != "start":
            raise BadRequest('a live transcription starts with {"type": "start", ...}')
        return start

    @staticmethod
    def _control(text: str) -> str:
        """A text frame after the start: ``finish``, ``cancel``, or "" (ignored)."""
        try:
            data = json.loads(text)
        except ValueError:
            return ""
        kind = data.get("type") if isinstance(data, dict) else ""
        return kind if kind in ("finish", "cancel") else ""

    @staticmethod
    async def _send(websocket: WebSocket, event: StreamEvent) -> None:
        await websocket.send_text(json.dumps(Codec.encode(event)))

    async def _refuse(self, websocket: WebSocket, code: str, message: str, **extra) -> None:
        """One ``error`` event (the error body's ``error``), sent if the client still listens."""
        detail = ErrorDetail(message, code or ErrorCode.ENGINE_ERROR, **extra).to_dict()
        try:
            await self._send(websocket, StreamEvent(StreamEventType.ERROR, error=detail))
        except (WebSocketDisconnect, RuntimeError):
            _LOG.debug("a live transcription's client left before its error: %s", message)

    @staticmethod
    async def _close(websocket: WebSocket) -> None:
        with contextlib.suppress(RuntimeError):  # already closed, by either side
            await websocket.close()
