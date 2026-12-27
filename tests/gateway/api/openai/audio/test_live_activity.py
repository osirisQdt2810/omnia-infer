"""``WebSocket /v1/audio/activity`` (1.7, D52) through ``LiveAudioRouter``: audio in, windows'
probabilities out, until the client goes."""

from __future__ import annotations

import json

from fastapi import FastAPI
from fastapi.testclient import TestClient

from omnia_infer.gateway.api.openai.audio.live import LiveAudioRouter
from tests.gateway.live.models import Listener


def _client(model):
    app = FastAPI()
    app.include_router(LiveAudioRouter(model.way).router())
    return TestClient(app)


def test_a_stream_answers_ready_then_every_window_s_probability():
    model = Listener()
    with _client(model).websocket_connect("/v1/audio/activity") as socket:
        socket.send_text(json.dumps({"type": "start", "model": "silero-vad"}))
        ready = json.loads(socket.receive_text())
        heard = []
        socket.send_bytes(bytes(32000))
        for _ in range(31):  # an event covers at least one window
            event = json.loads(socket.receive_text())
            assert event["type"] == "activity" and event["first"] == len(heard)
            heard += event["probabilities"]
            if len(heard) >= 31:
                break
        socket.send_text(json.dumps({"type": "cancel"}))
        closed = socket.receive()
    assert (ready["type"], ready["window_ms"]) == ("ready", 32.0)
    assert len(heard) == 31
    assert closed["type"] == "websocket.close"
    assert model.calls[-1]["op"] == "cancel"


def test_a_finished_stream_releases_its_listen_on_the_worker():
    model = Listener()
    with _client(model).websocket_connect("/v1/audio/activity") as socket:
        socket.send_text(json.dumps({"type": "start"}))
        socket.receive_text()
        socket.send_bytes(bytes(2048))
        socket.send_text(json.dumps({"type": "finish"}))
        for _ in range(20):  # the few events left, then the close
            if socket.receive()["type"] == "websocket.close":
                break
        else:
            raise AssertionError("the finished stream was not closed")
    ops = [call["op"] for call in model.calls]
    assert ops[0] == "open" and ops[-1] == "cancel" and ops.count("cancel") == 1


def test_no_start_and_a_refused_feed_are_one_error_event():
    with _client(Listener()).websocket_connect("/v1/audio/activity") as socket:
        socket.send_text('{"type": "hello"}')
        error = json.loads(socket.receive_text())
    assert error["error"]["code"] == "bad_request"
    assert "voice-activity stream starts with" in error["error"]["message"]

    with _client(Listener(refuse="feed")).websocket_connect("/v1/audio/activity") as socket:
        socket.send_text(json.dumps({"type": "start"}))
        socket.receive_text()
        socket.send_bytes(bytes(2048))
        error = json.loads(socket.receive_text())
        assert socket.receive()["type"] == "websocket.close"
    assert (error["type"], error["error"]["message"]) == ("error", "feed refused")
