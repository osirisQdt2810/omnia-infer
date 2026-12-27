"""``TranscriptStreamSession``: the start checked (a model that streams, a language it streams,
a rate in range), the audio forwarded in feeds, a partial when the text changes, one endpoint
after the pause, the final from the model's full context or the start's final model."""

from __future__ import annotations

import pytest

from omnia_infer.client.schemas.openai.transcription import StreamEventType, StreamStart
from omnia_infer.core.errors import BadRequest
from omnia_infer.server.services.failures import LanguageUnsupported
from omnia_infer.server.services.speech.streams.transcript import (
    FEED_SECONDS,
    TranscriptStreamSession,
)
from omnia_infer.server.services.speech.worker_stream import StreamFailure
from tests.server.services.speech.fake_inference import FakeInference

RATE = 16000


def _pcm(seconds):
    return bytes(int(seconds * RATE) * 2)


async def test_a_stream_opens_feeds_and_finishes_on_the_model():
    inference = FakeInference(speech_end=0.1)
    session = TranscriptStreamSession(inference, StreamStart(model="parakeet-tdt-0.6b-v2",
                                                             language="en"),
                                      {"X-Omnia-Mode": "gpu"}, session_id="s1")

    ready = await session.open()
    session.add_audio(_pcm(FEED_SECONDS / 2))
    assert not session.due
    session.add_audio(_pcm(FEED_SECONDS))
    assert session.due
    fed = await session.feed()
    session.add_audio(_pcm(1.2))
    again = await session.feed()
    done = await session.finish()

    assert (ready.type, ready.model, ready.languages) == (
        StreamEventType.READY, "parakeet-tdt-0.6b-v2", ("en",))
    assert [(e.type, e.text) for e in fed] == [(StreamEventType.PARTIAL, "how do")]
    assert [e.type for e in again] == [StreamEventType.ENDPOINT]
    assert [(e.type, e.text, e.final_model) for e in done] == [
        (StreamEventType.FINAL, "How do I?", "parakeet-tdt-0.6b-v2")]
    assert [c["op"] for c in inference.calls] == ["open", "feed", "feed", "finish"]
    first = inference.calls[0]
    assert first["path"] == "/v1/audio/stream" and first["headers"]["x-omnia-mode"] == "gpu"
    assert (first["form"].get("session"), first["form"].get("sample_rate")) == ("s1", "16000")


async def test_a_final_model_decodes_the_whole_utterance_instead():
    inference = FakeInference()
    session = TranscriptStreamSession(inference, StreamStart(final_model="whisper-large-v3"))
    await session.open()
    session.add_audio(_pcm(0.5))

    (_partial, final) = await session.finish()

    assert (final.text, final.final_model, final.audio_seconds) == (
        "by whisper-large-v3", "whisper-large-v3", 0.5)
    assert [c["op"] for c in inference.calls] == ["open", "feed", "cancel", ""]
    wav = inference.calls[-1]["form"].files["file"]
    assert wav[:4] == b"RIFF" and len(wav) == 44 + len(_pcm(0.5))


async def test_a_model_without_the_stream_capability_is_refused():
    session = TranscriptStreamSession(FakeInference("whisper-large-v3"), StreamStart())
    with pytest.raises(BadRequest, match="cannot transcribe live"):
        await session.open()


async def test_a_language_the_model_does_not_stream_is_refused_with_those_it_does():
    session = TranscriptStreamSession(FakeInference(), StreamStart(language="vi"))
    with pytest.raises(LanguageUnsupported) as caught:
        await session.open()
    assert caught.value.extra == {"languages": ["en"]}


async def test_a_rate_out_of_range_and_too_much_audio_are_refused():
    with pytest.raises(BadRequest, match="sample_rate"):
        await TranscriptStreamSession(FakeInference(), StreamStart(sample_rate=4000)).open()
    session = TranscriptStreamSession(FakeInference(), StreamStart(sample_rate=8000))
    with pytest.raises(BadRequest, match="at most 120 s"):
        session.add_audio(bytes(8000 * 2 * 121))


async def test_a_worker_s_refusal_is_a_stream_failure_with_its_code():
    session = TranscriptStreamSession(FakeInference(refuse="feed"), StreamStart())
    await session.open()
    session.add_audio(_pcm(0.4))
    with pytest.raises(StreamFailure) as caught:
        await session.feed()
    assert (caught.value.code, caught.value.message) == ("bad_request", "feed refused")


async def test_cancel_closes_the_worker_s_session_once():
    inference = FakeInference()
    session = TranscriptStreamSession(inference, StreamStart())
    await session.open()
    await session.cancel()
    await session.cancel()
    assert [c["op"] for c in inference.calls] == ["open", "cancel"]
