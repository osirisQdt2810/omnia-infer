"""``TranscriptStream`` and ``InferClient.stream_transcription``: the start frame, audio and the
controls out, events in, an error event raised as the error it carries."""

from __future__ import annotations

import json

import pytest

from omnia_infer.client import InferClient, InferError
from omnia_infer.client.schemas.openai.transcription import StreamEventType, StreamStart
from omnia_infer.client.streaming import TranscriptStream
from omnia_infer.client.streaming.websocket import BINARY, TEXT
from tests.client.streaming.socket_server import SocketServer


def test_a_stream_sends_its_start_audio_and_finish_and_reads_every_event():
    received = []

    def script(side):
        received.append(side.read())
        side.text(json.dumps({"type": "ready", "model": "m", "languages": ["en"]}))
        received.append(side.read())
        side.text(json.dumps({"type": "partial", "text": "how do", "audio_seconds": 0.32}))
        received.append(side.read())
        side.text(json.dumps({"type": "final", "text": "How do I?", "final_model": "m",
                              "future_field": 1}))
        side.close()

    server = SocketServer(script)
    client = InferClient(server.url, "k", mode="gpu")
    stream = client.stream_transcription(StreamStart(model="m", sample_rate=48000))
    events = stream.events()

    ready = next(events)
    stream.send_audio(b"\x01\x00" * 160)
    stream.send_audio(b"")
    partial = next(events)
    stream.finish()
    rest = list(events)
    server.join()

    assert (ready.type, ready.languages) == (StreamEventType.READY, ("en",))
    assert (partial.text, partial.audio_seconds) == ("how do", 0.32)
    assert [(e.type, e.text) for e in rest] == [(StreamEventType.FINAL, "How do I?")]
    start = json.loads(received[0][1])
    assert received[0][0] == TEXT and start["type"] == "start"
    assert (start["model"], start["sample_rate"]) == ("m", 48000)
    assert received[1] == (BINARY, b"\x01\x00" * 160)
    assert received[2] == (TEXT, b'{"type": "finish"}')
    assert "Authorization: Bearer k" in server.side.request
    assert "X-Omnia-Mode: gpu" in server.side.request
    assert "Content-Type" not in server.side.request


def test_an_error_event_raises_the_error_it_carries():
    def script(side):
        side.read()
        side.text(json.dumps({"type": "error", "error": {
            "message": "it streams en", "code": "language_unsupported", "languages": ["en"]}}))

    server = SocketServer(script)
    stream = TranscriptStream.open(server.url + "/v1/audio/stream", {},
                                   StreamStart(language="vi"))

    with pytest.raises(InferError) as caught:
        list(stream.events())
    server.join()

    assert (caught.value.status, caught.value.code) == (400, "language_unsupported")
    assert caught.value.extra == {"languages": ["en"]} and stream.closed


def test_cancel_says_so_and_closes():
    frames = []

    def script(side):
        frames.append(side.read())
        frames.append(side.read())
        frames.append(side.read())

    server = SocketServer(script)
    stream = TranscriptStream.open(server.url, {}, StreamStart())
    stream.cancel()
    server.join()

    assert json.loads(frames[1][1]) == {"type": "cancel"}
    assert frames[2][0] == 0x8 and stream.closed


@pytest.mark.parametrize("text", ["not json", "[1]", "{}"])
def test_a_message_that_is_no_event_is_refused(text):
    with pytest.raises(InferError, match="not an event"):
        TranscriptStream.decode(text)
