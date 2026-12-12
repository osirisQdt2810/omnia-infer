"""``RouteRequest``: the prompt's leading full chunks hashed and chained, the session kept only
as a digest, and nothing that is not a JSON object read for a prompt."""

from __future__ import annotations

import json

import pytest

from omnia_infer.inference.serving.routing.request import RouteRequest

CHUNK = RouteRequest.CHUNK_CHARS


def _chat(*messages, **extra) -> bytes:
    return json.dumps({"model": "m", "messages": list(messages), **extra}).encode()


def _system(text: str) -> dict:
    return {"role": "system", "content": text}


@pytest.mark.parametrize("length, count", [(0, 0), (CHUNK - 1, 0), (CHUNK, 1),
                                           (3 * CHUNK + 10, 3), (100 * CHUNK, 64)])
def test_only_full_chunks_count_up_to_the_most(length, count):
    assert len(RouteRequest.chained("x" * length)) == count


def test_a_shared_start_gives_equal_leading_hashes_and_they_diverge_after_it():
    shared = "a" * (2 * CHUNK)
    one = RouteRequest.chained(shared + "b" * (2 * CHUNK))
    two = RouteRequest.chained(shared + "c" * CHUNK + "b" * CHUNK)
    assert one[:2] == two[:2]
    assert one[2] != two[2]
    assert one[3] != two[3], "chained: equal text after a difference still differs"


def test_a_chat_prompt_reads_every_message_in_order():
    long = "word " * 400
    first = RouteRequest.of(_chat(_system(long), {"role": "user", "content": "one"}), {})
    second = RouteRequest.of(_chat(_system(long), {"role": "user", "content": "two"}), {})
    assert first.chunks and first.chunks == second.chunks[:len(first.chunks)]
    swapped = RouteRequest.of(_chat({"role": "user", "content": long}), {})
    assert swapped.chunks[0] != first.chunks[0], "the role is part of the text"


def test_tools_and_content_parts_are_read_whatever_their_key_order():
    tools = [{"type": "function", "function": {"name": "f", "description": "d" * 600}}]
    parts = [{"type": "text", "text": "t" * 600},
             {"type": "image_url", "image_url": {"url": "u", "detail": "low"}}]
    one = RouteRequest.of(_chat({"role": "user", "content": parts}, tools=tools), {})
    reordered_tools = [{"function": {"description": "d" * 600, "name": "f"}, "type": "function"}]
    reordered_parts = [{"text": "t" * 600, "type": "text"},
                       {"image_url": {"detail": "low", "url": "u"}, "type": "image_url"}]
    two = RouteRequest.of(_chat({"role": "user", "content": reordered_parts},
                                tools=reordered_tools), {})
    assert one.chunks and one.chunks == two.chunks


@pytest.mark.parametrize("field, value", [("prompt", "p" * 1200), ("prompt", ["p" * 600] * 2),
                                          ("input", "i" * 1200), ("input", ["i" * 700, "j" * 400])])
def test_completions_and_embeddings_read_their_prompt_or_input(field, value):
    body = json.dumps({"model": "m", field: value}).encode()
    assert len(RouteRequest.of(body, {}).chunks) == 2


@pytest.mark.parametrize("body", [
    b"",
    b"--boundary\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nm\r\n" + b"x" * 2000,
    b"{not json" + b"x" * 2000,
    json.dumps([{"messages": [_system("x" * 2000)]}]).encode(),
    _chat(_system("short")),
])
def test_what_has_no_readable_long_prompt_has_no_chunks(body):
    assert RouteRequest.of(body, {}).chunks == ()


def test_a_body_over_the_limit_is_not_read(monkeypatch):
    body = _chat(_system("x" * 2000), user="someone")
    monkeypatch.setattr(RouteRequest, "MAX_BODY_BYTES", len(body) - 1)
    request = RouteRequest.of(body, {"X-Session-Id": "abc"})
    assert request.chunks == () and request.session == RouteRequest._digest("abc")


def test_odd_shapes_never_raise():
    body = json.dumps({"messages": [1, {"role": 2, "content": {"a": 1}}, {"content": None},
                                    {"role": "user", "content": [3, "x"]}],
                       "tools": {"z": 1}, "user": 5}).encode()
    assert RouteRequest.of(body, {}).session == ""
    assert RouteRequest.of(b'{"prompt": 3, "input": [1, 2]}', {}) == RouteRequest()
    lone_surrogate = b'{"messages": [{"content": "\\ud800' + b"x" * 600 + b'"}]}'
    assert len(RouteRequest.of(lone_surrogate, {}).chunks) == 1


def test_the_header_beats_the_user_field_and_is_read_whatever_its_case():
    body = _chat(_system("hi"), user="from-body")
    assert RouteRequest.of(body, {"x-SESSION-id": " from-header "}).session == \
        RouteRequest._digest("from-header")
    assert RouteRequest.of(body, {}).session == RouteRequest._digest("from-body")
    assert RouteRequest.of(b"", {}).session == ""


def test_the_session_is_only_a_digest_and_never_shown():
    request = RouteRequest.of(_chat(_system("hi")), {"X-Session-Id": "learner-secret"})
    assert request.session and "learner-secret" not in request.session
    assert len(request.session) == 16
    assert "learner-secret" not in repr(request) and request.session not in repr(request)


def test_total_blocks_is_the_keyed_blocks_or_the_estimated_whole():
    assert RouteRequest().total_blocks == 0
    assert RouteRequest(blocks=(1, 2), block_tokens=16, prompt_tokens=40).total_blocks == 2
    assert RouteRequest(blocks=(1, 2), block_tokens=16, prompt_tokens=160).total_blocks == 10
    huge = RouteRequest(blocks=tuple(range(2048)), block_tokens=16, prompt_tokens=16 * 5000)
    assert huge.total_blocks == 2048  # a full keying's own bound: 0.18's share, unchanged
    assert RouteRequest(blocks=(1,), prompt_tokens=99).total_blocks == 1
