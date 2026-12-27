"""``AudioSocket``: a client that goes ends its stream quietly."""

from __future__ import annotations

import json

from fastapi import WebSocketDisconnect

from omnia_infer.client.schemas.openai.transcription import ActivityStart
from omnia_infer.gateway.live.audio_socket import AudioSocket


class _Session:
    due = False

    def __init__(self):
        self.cancelled = 0

    async def open(self):
        return ActivityStart("m")

    async def cancel(self):
        self.cancelled += 1


class _GoneClient:
    """A client that starts, then drops the connection: the server's close then fails, as
    Starlette's does over a dead transport."""

    headers: dict = {}

    async def accept(self):
        pass

    async def receive_text(self):
        return json.dumps({"type": "start", "model": "m"})

    async def send_text(self, text):
        pass

    async def receive(self):
        return {"type": "websocket.disconnect"}

    async def close(self):
        raise WebSocketDisconnect(code=1006)


async def test_a_client_that_dropped_ends_the_session_and_raises_nothing():
    session = _Session()

    await AudioSocket(_GoneClient(), ActivityStart, "a stream",
                      lambda _start, _headers: session).serve()

    assert session.cancelled == 1
