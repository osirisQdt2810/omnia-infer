from __future__ import annotations

import pytest

from omnia_infer.client import InferClient
from omnia_infer.client.errors import ErrorCode, InferError
from omnia_infer.client.schemas.openai.chat import ChatCompletionRequest, ChatMessage
from tests.client.helpers import FakeTransport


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
    from omnia_infer.client.schemas.openai.speech import SpeechRequest

    transport = FakeTransport([(200, b"\x00\x01mp3-bytes")])
    client = InferClient("http://127.0.0.1:8721", transport=transport)
    audio = client.speak(SpeechRequest("kokoro-82m", "hello", voice="af_heart"))
    assert audio == b"\x00\x01mp3-bytes"


def test_health_reads_the_servers_version():
    transport = FakeTransport([(200, {"status": "ok", "version": "0.7.0"})])
    client = InferClient("http://127.0.0.1:8721", transport=transport)
    health = client.health()
    assert (health.status, health.version) == ("ok", "0.7.0")
    assert transport.calls[0]["url"].endswith("/health")


def test_models_lists_what_is_installed_and_where_it_runs_now():
    transport = FakeTransport([(200, {"data": [{"id": "qwen3-4b", "kind": "text",
                                                "modes": ["cpu", "gpu"],
                                                "loaded_modes": ["gpu"]}]})])
    client = InferClient("http://127.0.0.1:8721", transport=transport)
    model = client.models().data[0]
    assert (model.id, model.kind) == ("qwen3-4b", "text")
    assert model.modes == ("cpu", "gpu") and model.loaded_modes == ("gpu",)


def test_a_mode_goes_with_every_request_as_the_mode_header_never_in_the_body():
    transport = FakeTransport([(200, {"id": "x", "model": "qwen3-4b", "choices": []}),
                               (200, {"text": "hi"})])
    client = InferClient("http://127.0.0.1:8721", transport=transport, mode="cpu")
    client.chat(ChatCompletionRequest("qwen3-4b"))
    client.transcribe("whisper-small.en", b"RIFF")
    assert [call["headers"]["X-Omnia-Mode"] for call in transport.calls] == ["cpu", "cpu"]
    assert b'"model": "qwen3-4b"' in transport.calls[0]["body"]


def test_without_a_mode_no_mode_header_is_sent():
    transport = FakeTransport([(200, {"id": "x", "model": "qwen3-4b", "choices": []})])
    InferClient("http://127.0.0.1:8721", transport=transport).chat(
        ChatCompletionRequest("qwen3-4b"))
    assert "X-Omnia-Mode" not in transport.calls[0]["headers"]


def test_stream_chat_yields_raw_sse_bytes_on_success():
    transport = FakeTransport([(200, [b"data: one\n\n", b"data: two\n\n"])])
    client = InferClient("http://127.0.0.1:8721", transport=transport)

    chunks = list(client.stream_chat(ChatCompletionRequest("qwen3-4b")))

    assert chunks == [b"data: one\n\n", b"data: two\n\n"]


def test_stream_chat_raises_infer_error_on_an_http_error_before_any_chunk():
    """The real bug this is for: a caller iterating stream_chat() for chat chunks must never
    see the error JSON body as if it were one — PR B's own relay to the reviewer webview
    depends on this."""
    transport = FakeTransport([(503, {"error": {"message": "loading",
                                                "type": "model_not_ready",
                                                "code": "model_not_ready", "model": "qwen3-4b"}})])
    client = InferClient("http://127.0.0.1:8721", transport=transport)

    with pytest.raises(InferError) as excinfo:
        next(client.stream_chat(ChatCompletionRequest("qwen3-4b")))

    assert excinfo.value.status == 503 and excinfo.value.code == "model_not_ready"


def test_a_busy_engine_is_raised_as_engine_busy_with_its_status():
    transport = FakeTransport([(503, {"error": {"message": "'qwen' cannot start right now",
                                                "type": "engine_busy", "code": "engine_busy",
                                                "param": None}})])
    client = InferClient("http://127.0.0.1:8721", transport=transport)

    with pytest.raises(InferError) as excinfo:
        client.chat(ChatCompletionRequest("qwen"))

    assert excinfo.value.status == 503 and excinfo.value.code == ErrorCode.ENGINE_BUSY


def test_a_phoneme_model_s_reply_decodes_and_the_reference_goes_in_the_form():
    transport = FakeTransport([(200, {
        "task": "transcribe", "text": "s t oʊ v", "segments": [], "confidence": 0.8,
        "phoneme_inventory": "espeak-ipa", "reference_inventory": "cmudict-ipa",
        "reference_phonemes": [{"word": "serve", "phonemes": ["s", "ˈɜː", "v"]}],
        "phonemes": [{"phoneme": "s", "start": 0.0, "end": 0.08, "probability": 0.9}]})])
    client = InferClient("http://127.0.0.1:8721", transport=transport)

    reply = client.transcribe("wav2vec2-phonemes-large", b"RIFF", reference_text="serve",
                              response_format="verbose_json")

    assert reply.phoneme_inventory == "espeak-ipa" and reply.reference_inventory == "cmudict-ipa"
    assert reply.reference_phonemes[0].word == "serve"
    assert reply.reference_phonemes[0].phonemes == ("s", "ˈɜː", "v")
    assert (reply.phonemes[0].phoneme, reply.phonemes[0].end) == ("s", 0.08)
    assert b'name="reference_text"' in transport.calls[0]["body"]


def test_an_older_reply_has_no_phonemes_and_a_null_logprob_decodes():
    transport = FakeTransport([(200, {"text": "hi", "segments": [
        {"id": 0, "start": 0.0, "end": 1.0, "text": "hi", "avg_logprob": None}]})])
    client = InferClient("http://127.0.0.1:8721", transport=transport)

    reply = client.transcribe("moonshine-base", b"abc")

    assert (reply.phoneme_inventory, reply.reference_phonemes, reply.phonemes) == ("", (), ())
    assert reply.segments[0].avg_logprob is None


def test_score_sends_one_candidates_part_each_and_decodes_the_scores():
    transport = FakeTransport([(200, {"model": "whisper-base", "language": "en",
                                      "duration": 0.68, "scores": [
                                          {"text": "Pounce.", "logprob": -1.36, "tokens": 3},
                                          {"text": "Pounds.", "logprob": -0.9, "tokens": 3}]})])
    client = InferClient("http://127.0.0.1:8721", transport=transport)

    reply = client.score("whisper-base", b"RIFF", ["Pounce.", "Pounds."], language="en")

    assert [(s.text, s.logprob) for s in reply.scores] == [("Pounce.", -1.36),
                                                           ("Pounds.", -0.9)]
    assert (reply.model, reply.language, reply.duration) == ("whisper-base", "en", 0.68)
    call = transport.calls[0]
    assert call["url"] == "http://127.0.0.1:8721/v1/audio/score"
    assert call["body"].count(b'name="candidates"') == 2
    assert b"Pounce." in call["body"] and b"Pounds." in call["body"]


def test_a_phoneme_model_s_scores_decode_with_their_phonemes_and_what_it_heard():
    transport = FakeTransport([(200, {
        "model": "wav2vec2-phonemes-large", "language": "en", "duration": 0.7,
        "phoneme_inventory": "espeak-ipa", "heard": "p aʊ n s", "scores": [
            {"text": "pounce", "logprob": -0.4, "tokens": 4,
             "phonemes": ["p", "aʊ", "n", "s"]},
            {"text": "Xyzzy", "logprob": -23.0259, "tokens": 0, "phonemes": []}]})])
    client = InferClient("http://127.0.0.1:8721", transport=transport)

    reply = client.score("wav2vec2-phonemes-large", b"RIFF", ["pounce", "Xyzzy"])

    assert (reply.heard, reply.phoneme_inventory) == ("p aʊ n s", "espeak-ipa")
    assert reply.scores[0].phonemes == ("p", "aʊ", "n", "s")
    assert (reply.scores[1].tokens, reply.scores[1].phonemes) == (0, ())


def test_a_whisper_score_has_no_phonemes():
    transport = FakeTransport([(200, {"scores": [{"text": "a", "logprob": -1.0, "tokens": 1}]})])
    reply = InferClient("http://127.0.0.1:8721", transport=transport).score("whisper-base",
                                                                             b"RIFF", ["a"])
    assert (reply.heard, reply.phoneme_inventory, reply.scores[0].phonemes) == ("", "", ())


def test_neighbours_asks_for_a_word_and_decodes_its_sound_alikes():
    transport = FakeTransport([(200, {"word": "pounce", "language": "en",
                                      "neighbours": ["pounds", "bounce"]})])
    client = InferClient("http://127.0.0.1:8721", transport=transport)

    reply = client.neighbours("pounce", limit=2)

    assert reply.neighbours == ("pounds", "bounce")
    assert transport.calls[0]["url"] == (
        "http://127.0.0.1:8721/v1/audio/neighbours?word=pounce&limit=2&language=en")


def test_ocr_sends_the_file_and_its_fields_as_a_form_and_decodes_the_page():
    """1.6: ``POST /v1/ocr``: a PDF's page and dpi go as form fields; the reply decodes into an
    ``OcrPage`` of blocks, lines and words."""
    word = {"text": "Hello", "bbox": [10, 20, 60, 40], "confidence": 0.98}
    transport = FakeTransport([(200, {
        "object": "ocr.page", "model": "pp-ocrv6-small", "reader": "rapidocr", "language": "en",
        "page": 2, "pages": 3, "dpi": 300, "width": 2550, "height": 3300, "text": "Hello",
        "blocks": [{"bbox": [10, 20, 60, 40], "confidence": 0.98, "lines": [
            {**word, "words": [word]}]}]})])
    client = InferClient("http://127.0.0.1:8721", transport=transport)
    page = client.ocr("pp-ocrv6-small", b"%PDF-1.7 ...", "book.pdf", page=2, dpi=300)
    call = transport.calls[0]
    assert call["url"] == "http://127.0.0.1:8721/v1/ocr"
    assert call["headers"]["Content-Type"].startswith("multipart/form-data; boundary=")
    for part in (b'name="model"\r\n\r\npp-ocrv6-small', b'name="language"\r\n\r\nen',
                 b'name="page"\r\n\r\n2', b'name="dpi"\r\n\r\n300', b'filename="book.pdf"',
                 b"%PDF-1.7 ..."):
        assert part in call["body"]
    assert (page.text, page.page, page.pages, page.dpi, page.reader) == ("Hello", 2, 3, 300,
                                                                         "rapidocr")
    assert page.blocks[0].lines[0].words[0].bbox == (10, 20, 60, 40)


def test_ocr_leaves_the_dpi_to_the_server_unless_asked():
    transport = FakeTransport([(200, {"text": "", "blocks": []})])
    InferClient("http://127.0.0.1:8721", transport=transport).ocr("m", b"\x89PNG")
    assert b'name="dpi"' not in transport.calls[0]["body"]
    assert b'name="page"\r\n\r\n0' in transport.calls[0]["body"]
