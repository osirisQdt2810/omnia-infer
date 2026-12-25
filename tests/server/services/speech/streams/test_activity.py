"""``ActivityStreamSession`` (1.7, D52): a feed as soon as a window is whole, everything that
waits at once, windows numbered without a gap, and what it refuses."""

from __future__ import annotations

import json
import types

import pytest

from omnia_infer.client.schemas.openai.transcription import ActivityEventType, ActivityStart
from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.core.errors import BadRequest
from omnia_infer.core.multipart_form import MultipartForm
from omnia_infer.server.services.speech import ActivityStreamSession, StreamFailure
from omnia_infer.server.services.speech.streams import activity


class FakeWorker:
    """An ``InferenceService`` whose worker answers 0.5 for every 32 ms window it completes,
    needing ``delay_ms`` more audio to finish one."""

    def __init__(self, *, delay_ms: float = 0.0, refuse: str = "") -> None:
        self.delay_ms, self.refuse = delay_ms, refuse
        self.calls: list[dict] = []
        self.received = self.windows = 0
        self.resolver = self

    async def resolve(self, kind, call):
        assert kind == "vad"
        return ModelRef("silero-vad", Mode.CPU)

    async def call(self, kind, call):
        form = MultipartForm.parse(call.headers["content-type"], call.body)
        op, pcm = form.get("op"), form.files.get("file", b"")
        self.calls.append({"path": call.path, "op": op, "bytes": len(pcm),
                           "model": form.get("model")})
        if op == self.refuse:
            return self._reply(400, {"error": {"message": f"{op} refused"}})
        if op == "open":
            return self._reply(200, {"window_ms": 32.0, "delay_ms": self.delay_ms})
        self.received += len(pcm)
        seconds = self.received / 2 / int(form.get("sample_rate")) - self.delay_ms / 1000
        whole = max(0, int(seconds / 0.032 + 1e-9))
        first, new, self.windows = self.windows, whole - self.windows, whole
        return self._reply(200, {"first": first, "probabilities": [0.5] * new})

    @staticmethod
    def _reply(status, body):
        return types.SimpleNamespace(response=types.SimpleNamespace(
            status_code=status, content=json.dumps(body).encode()))


def _ms(milliseconds, rate=16000):
    return bytes(int(rate * milliseconds / 1000) * 2)


async def test_it_feeds_as_soon_as_a_window_is_whole_and_no_sooner():
    worker = FakeWorker(delay_ms=0.5)
    session = ActivityStreamSession(worker, ActivityStart("silero-vad", 48000))
    ready = await session.open()
    assert (ready.type, ready.model, ready.window_ms) == (
        ActivityEventType.READY, "silero-vad", 32.0)

    fed = []
    for _ in range(8):  # 160 ms of 20 ms frames
        session.add_audio(_ms(20, 48000))
        if session.due:
            fed += await session.feed()

    assert [(e.first, len(e.probabilities)) for e in fed] == [(0, 1), (1, 1), (2, 1), (3, 1)]
    assert len(worker.calls) == 1 + 4  # the open, and no feed that brings nothing
    assert {call["path"] for call in worker.calls} == {"/v1/audio/activity"}


async def test_what_arrived_while_a_call_was_out_goes_at_once():
    worker = FakeWorker()
    session = ActivityStreamSession(worker, ActivityStart())
    await session.open()
    session.add_audio(_ms(320))
    (event,) = await session.feed()
    assert (event.first, len(event.probabilities)) == (0, 10) and not session.due
    assert await session.feed() == []


async def test_a_bad_rate_too_long_a_recording_and_a_worker_left_behind_are_refused(monkeypatch):
    with pytest.raises(BadRequest, match="sample_rate"):
        await ActivityStreamSession(FakeWorker(), ActivityStart(sample_rate=10)).open()

    monkeypatch.setattr(activity, "MAX_WAITING_SECONDS", 0.1)
    session = ActivityStreamSession(FakeWorker(), ActivityStart())
    await session.open()
    with pytest.raises(BadRequest, match="faster"):
        session.add_audio(_ms(200))

    monkeypatch.setattr(activity, "MAX_SECONDS", 0.05)
    session = ActivityStreamSession(FakeWorker(), ActivityStart())
    await session.open()
    with pytest.raises(BadRequest, match="at most"):
        session.add_audio(_ms(80))


async def test_a_worker_s_refusal_carries_its_message_and_cancel_is_safe_twice():
    worker = FakeWorker(refuse="feed")
    session = ActivityStreamSession(worker, ActivityStart())
    await session.open()
    session.add_audio(_ms(40))
    with pytest.raises(StreamFailure, match="feed refused"):
        await session.feed()
    await session.cancel()
    await session.cancel()
    assert [call["op"] for call in worker.calls] == ["open", "feed", "cancel"]
