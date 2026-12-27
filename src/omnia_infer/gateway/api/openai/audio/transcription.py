"""``TranscriptionRouter``: ``POST /v1/audio/transcriptions`` and, an Omnia extension (1.3), ``POST
/v1/audio/score`` (candidate transcripts scored against one clip, by a model with the ``score``
capability). Both take a recording as a multipart form, forwarded whole to a speech model."""

from __future__ import annotations

from typing import ClassVar

from fastapi import APIRouter, Request, Response

from omnia_infer.core.errors import TooLarge
from omnia_infer.gateway.api.policy import MAX_BODY_BYTES, CappedBody
from omnia_infer.gateway.pipeline.inference import InferenceService, UpstreamCall


class TranscriptionRouter:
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

    def __init__(self, inference: InferenceService) -> None:
        self.inference = inference

    def router(self) -> APIRouter:
        router = APIRouter()
        router.add_api_route("/v1/audio/transcriptions", self.transcribe, methods=["POST"],
                             openapi_extra=self.TRANSCRIPTION_BODY,
                             responses=self.TRANSCRIPTION_REPLY)
        router.add_api_route("/v1/audio/score", self.score, methods=["POST"],
                             openapi_extra=self.SCORE_BODY, responses=self.SCORE_REPLY)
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
