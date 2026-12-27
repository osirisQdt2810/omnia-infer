"""``WebSocket /v1/audio/stream`` (1.5, D50) through ``AudioRouter``: the start, then audio and
events both ways; ``finish`` brings the final and the close; a refusal is one error event."""

from __future__ import annotations

import json

from fastapi import FastAPI
from fastapi.testclient import TestClient

from omnia_infer.gateway.api.openai.audio.transcription import AudioRouter
from omnia_infer.gateway.live.streams.transcript.stream import FEED_SECONDS
from tests.gateway.api.openai.audio.sound_alikes.fake_inference import FakeInference


def _client(inference):
    app = FastAPI()
    app.include_router(AudioRouter(inference, voices=None).router())
    return TestClient(app)


def _start(**fields):
    return json.dumps({"type": "start", "model": "parakeet-tdt-0.6b-v2", **fields})


def test_a_stream_answers_ready_partials_and_the_final_then_closes():
    inference = FakeInference(speech_end=0.0)
    with _client(inference).websocket_connect("/v1/audio/stream",
                                              headers={"X-Omnia-Mode": "gpu"}) as socket:
        socket.send_text(_start(language="en"))
        ready = json.loads(socket.receive_text())
        socket.send_bytes(bytes(int(FEED_SECONDS * 16000) * 2))
        partial = json.loads(socket.receive_text())
        socket.send_bytes(bytes(int(1.3 * 16000) * 2))
        endpoint = json.loads(socket.receive_text())
        socket.send_text(json.dumps({"type": "finish"}))
        final = json.loads(socket.receive_text())
        closed = socket.receive()

    assert (ready["type"], ready["languages"]) == ("ready", ["en"])
    assert (partial["type"], partial["text"]) == ("partial", "how do")
    assert endpoint["type"] == "endpoint"
    assert (final["type"], final["text"]) == ("final", "How do I?")
    assert closed["type"] == "websocket.close"
    assert inference.calls[0]["headers"]["x-omnia-mode"] == "gpu"
    assert inference.calls[-1]["op"] == "finish"


def test_a_refused_start_is_one_error_event_then_the_close():
    with _client(FakeInference()).websocket_connect("/v1/audio/stream") as socket:
        socket.send_text(_start(language="vi"))
        error = json.loads(socket.receive_text())
        closed = socket.receive()

    assert error["type"] == "error"
    assert (error["error"]["code"], error["error"]["languages"]) == ("language_unsupported",
                                                                     ["en"])
    assert closed["type"] == "websocket.close"


def test_a_first_frame_that_is_no_start_is_refused():
    with _client(FakeInference()).websocket_connect("/v1/audio/stream") as socket:
        socket.send_text('{"type": "hello"}')
        error = json.loads(socket.receive_text())
    assert error["error"]["code"] == "bad_request"


def test_cancel_closes_the_model_s_session_without_a_final():
    inference = FakeInference()
    with _client(inference).websocket_connect("/v1/audio/stream") as socket:
        socket.send_text(_start())
        socket.receive_text()
        socket.send_text(json.dumps({"type": "cancel"}))
        closed = socket.receive()
    assert closed["type"] == "websocket.close"
    assert [c["op"] for c in inference.calls] == ["open", "cancel"]


def test_a_worker_s_refusal_mid_stream_is_an_error_event():
    inference = FakeInference(refuse="feed")
    with _client(inference).websocket_connect("/v1/audio/stream") as socket:
        socket.send_text(_start())
        socket.receive_text()
        socket.send_bytes(bytes(int(FEED_SECONDS * 16000) * 2))
        error = json.loads(socket.receive_text())
    assert (error["type"], error["error"]["message"]) == ("error", "feed refused")
