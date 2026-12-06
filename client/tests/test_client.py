from __future__ import annotations

import pytest

from omnia_infer_client.client import InferClient
from omnia_infer_client.errors import InferError
from omnia_infer_client.schemas.openai.chat import ChatCompletionRequest, ChatMessage
from tests.helpers import FakeTransport


def test_chat_sends_a_bearer_token_and_decodes_the_reply():
    transport = FakeTransport([(200, {"id": "x", "model": "qwen3-4b", "choices": [
        {"index": 0, "message": {"role": "assistant", "content": "hi"}}]})])
    client = InferClient("http://127.0.0.1:8721", "omnia-abc", transport=transport)
    reply = client.chat(ChatCompletionRequest("qwen3-4b", (ChatMessage("user", "hi"),)))
    assert reply.choices[0].message.content == "hi"
    assert transport.calls[0]["headers"]["Authorization"] == "Bearer omnia-abc"
    assert transport.calls[0]["url"] == "http://127.0.0.1:8721/v1/chat/completions"


def test_an_error_body_raises_infer_error():
    transport = FakeTransport([(503, {"error": {"message": "loading", "type": "model_not_ready",
                                                "code": "model_not_ready", "model": "qwen3-4b"}})])
    client = InferClient("http://127.0.0.1:8721", transport=transport)
    with pytest.raises(InferError) as excinfo:
        client.chat(ChatCompletionRequest("qwen3-4b"))
    assert excinfo.value.status == 503 and excinfo.value.extra["model"] == "qwen3-4b"


def test_transcribe_builds_a_multipart_body_and_reads_a_plain_reply():
    transport = FakeTransport([(200, {"text": "hello", "model": "whisper-small.en"})])
    client = InferClient("http://127.0.0.1:8721", transport=transport)
    reply = client.transcribe("whisper-small.en", b"RIFF....", language="en")
    assert reply.text == "hello"
    body = transport.calls[0]["body"]
    assert b'name="model"' in body and b"whisper-small.en" in body
    assert b'name="language"' in body and b"RIFF...." in body


def test_transcribe_decodes_verbose_shape_when_segments_are_present():
    transport = FakeTransport([(200, {"text": "hi", "segments": [], "words": []})])
    client = InferClient("http://127.0.0.1:8721", transport=transport)
    reply = client.transcribe("whisper-small.en", b"abc")
    assert reply.segments == () and reply.words == ()


def test_speak_returns_raw_audio_bytes():
    from omnia_infer_client.schemas.openai.speech import SpeechRequest

    transport = FakeTransport([(200, b"\x00\x01mp3-bytes")])
    client = InferClient("http://127.0.0.1:8721", transport=transport)
    audio = client.speak(SpeechRequest("kokoro-82m", "hello", voice="af_heart"))
    assert audio == b"\x00\x01mp3-bytes"


def test_models_lists_what_is_served_without_starting_anything():
    transport = FakeTransport([(200, {"data": [{"id": "qwen3-4b", "kind": "text"}]})])
    client = InferClient("http://127.0.0.1:8721", transport=transport)
    listing = client.models()
    assert listing.data[0].id == "qwen3-4b" and listing.data[0].kind == "text"
