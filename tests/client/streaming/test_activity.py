"""``ActivityStream`` and ``InferClient.stream_activity``: the start and the audio out, windows'
probabilities in, and a reader that ends when its own side closes."""

from __future__ import annotations

import json
import threading

from omnia_infer.client import InferClient
from omnia_infer.client.schemas.openai.transcription import ActivityEventType, ActivityStart
from tests.client.streaming.socket_server import SocketServer


def test_a_stream_sends_its_start_and_audio_and_reads_the_windows():
    received = []

    def script(side):
        received.append(side.read())
        side.text(json.dumps({"type": "ready", "model": "silero-vad", "window_ms": 32.0}))
        received.append(side.read())
        side.text(json.dumps({"type": "activity", "first": 3, "probabilities": [0.1, 0.9]}))
        side.close()

    server = SocketServer(script)
    stream = InferClient(server.url, "k").stream_activity(ActivityStart("silero-vad", 48000))
    events = stream.events()
    ready = next(events)
    stream.send_audio(b"\x01\x00" * 960)
    (heard,) = list(events)
    server.join()

    assert (ready.type, ready.window_ms) == (ActivityEventType.READY, 32.0)
    assert (heard.first, heard.probabilities) == (3, (0.1, 0.9))
    assert json.loads(received[0][1]) == {"type": "start", "model": "silero-vad",
                                          "sample_rate": 48000}
    assert "GET /v1/audio/activity" in server.side.request
    assert "Authorization: Bearer k" in server.side.request


def test_a_reader_waiting_when_its_own_side_closes_ends_quietly():
    let_go = threading.Event()

    def script(side):
        side.read()
        let_go.wait(5)

    server = SocketServer(script)
    stream = InferClient(server.url).stream_activity(ActivityStart())
    ended = []
    reader = threading.Thread(target=lambda: ended.append(list(stream.events())))
    reader.start()
    stream.cancel()
    let_go.set()
    reader.join(5)
    server.join()
    assert ended == [[]] and stream.closed
