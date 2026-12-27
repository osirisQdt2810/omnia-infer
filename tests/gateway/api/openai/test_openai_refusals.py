"""A call the engine refuses is refused on every ``/v1`` route that forwards one: its status and
its error reach the client as they are, never a 200 with nothing in it."""

from __future__ import annotations

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from omnia_infer.gateway.api.openai.audio.speech import SpeechRouter
from omnia_infer.gateway.api.openai.audio.transcription import TranscriptionRouter
from omnia_infer.gateway.api.openai.language.chat import ChatRouter
from omnia_infer.gateway.api.openai.language.completions import CompletionsRouter
from omnia_infer.gateway.api.openai.language.embeddings import EmbeddingsRouter
from omnia_infer.gateway.api.openai.vision.images import ImagesRouter
from omnia_infer.gateway.api.openai.vision.ocr import OcrRouter
from omnia_infer.gateway.pipeline.inference import Forwarded

CLIP = {"file": ("a.wav", b"RIFF....WAVE", "audio/wav")}
#: Every route that forwards a call, with a request it takes.
CALLS = {
    "/v1/chat/completions": {"json": {"model": "m", "messages": []}},
    "/v1/completions": {"json": {"model": "m", "prompt": "hi"}},
    "/v1/embeddings": {"json": {"model": "m", "input": "hi"}},
    "/v1/images/generations": {"json": {"model": "m", "prompt": "a cat"}},
    "/v1/ocr": {"files": {"file": ("page.png", b"\x89PNG....", "image/png")}},
    "/v1/audio/speech": {"json": {"model": "m", "input": "hi"}},
    "/v1/audio/transcriptions": {"files": CLIP},
    "/v1/audio/score": {"files": CLIP, "data": {"candidates": ["pounce"]}},
}


class Engine:
    """``InferenceService.call``, answered with one reply."""

    def __init__(self, reply: httpx.Response) -> None:
        self.reply = reply

    async def call(self, kind, call) -> Forwarded:
        return Forwarded(self.reply, replica=None)


def _client(reply: httpx.Response) -> TestClient:
    engine, app = Engine(reply), FastAPI()
    for router in (ChatRouter(engine), CompletionsRouter(engine), EmbeddingsRouter(engine),
                   ImagesRouter(engine), OcrRouter(engine), TranscriptionRouter(engine),
                   SpeechRouter(engine)):
        app.include_router(router.router())
    return TestClient(app)


@pytest.mark.parametrize("status, code", [(400, "bad_request"), (413, "too_large"),
                                          (500, "engine_error"), (503, "engine_busy")])
@pytest.mark.parametrize("path", CALLS)
def test_a_refused_call_keeps_the_engines_status_and_error(path, status, code):
    error = {"error": {"message": "the input is too long", "type": "x", "code": code}}
    response = _client(httpx.Response(status, json=error)).post(path, **CALLS[path])
    assert (response.status_code, response.json()) == (status, error)
    assert response.headers["content-type"] == "application/json"


@pytest.mark.parametrize("path", CALLS)
def test_an_error_that_is_not_json_is_passed_on_too(path):
    reply = httpx.Response(502, text="Bad Gateway")
    response = _client(reply).post(path, **CALLS[path])
    assert (response.status_code, response.text) == (502, "Bad Gateway")


def test_an_answered_embedding_and_picture_come_back_in_their_schemas():
    vector = {"object": "list", "model": "m", "usage": {"prompt_tokens": 1},
              "data": [{"object": "embedding", "index": 0, "embedding": [0.5, 1.0]}]}
    answered = _client(httpx.Response(200, json=vector)).post(
        "/v1/embeddings", **CALLS["/v1/embeddings"])
    assert answered.status_code == 200
    assert answered.json()["data"][0]["embedding"] == [0.5, 1.0]
    picture = {"created": 1, "data": [{"b64_json": "aGk="}]}
    drawn = _client(httpx.Response(200, json=picture)).post(
        "/v1/images/generations", **CALLS["/v1/images/generations"])
    assert drawn.status_code == 200 and drawn.json()["data"][0]["b64_json"] == "aGk="
