"""``LocalTokenizer`` and ``encode()`` over the synthetic tokenizers: ``ok``, ``partial`` and
``unsupported`` at the ``inline_chars`` edge, the digest, a populate job, a completion with
special tokens, the self-check turning Metaspace splicing off, and a store shared by
fingerprint."""

from __future__ import annotations

import json

import pytest

from omnia_infer.inference.engines.kv.keys import BlockKeys
from omnia_infer.inference.serving.prompts import local
from omnia_infer.inference.serving.prompts.local import (
    LocalTokenizer,
    TokenizeJob,
    TokenizeResult,
    encode,
)

tokenizers = pytest.importorskip("tokenizers")

SYSTEM = "You are a helpful assistant. " + "compass river signal island " * 40
CHAT = "/v1/chat/completions"


def _body(*turns: str, system: bool = True, **fields) -> bytes:
    messages = ([{"role": "system", "content": SYSTEM}] if system else []) + [
        {"role": "user" if i % 2 == 0 else "assistant", "content": t}
        for i, t in enumerate(turns)]
    return json.dumps({"model": "m", "messages": messages, "add_generation_prompt": True,
                       "add_special_tokens": False, **fields}).encode()


def _whole(files, body: bytes) -> list[int]:
    tokenizer = LocalTokenizer(files)
    text, special = tokenizer.text(json.loads(body))
    return tokenizer._tokenizer.encode(text, add_special_tokens=special).ids


@pytest.fixture(autouse=True)
def _fresh_lane():
    local._Lane.held.clear()
    yield
    local._Lane.held.clear()


def test_a_first_prompt_within_the_bound_is_encoded_whole(byte_level):
    body = _body("what is the tide")
    result = encode(TokenizeJob(byte_level, "m", CHAT, body, 16, inline_chars=1 << 20))
    ids = _whole(byte_level, body)
    assert result.status == "ok" and result.prompt_tokens == len(ids)
    assert BlockKeys.unpack(result.keys) == BlockKeys.of("m", 16, ids)
    assert result.digest == TokenizeResult.digest_of(ids) and result.cached_tokens == 0


def test_a_long_new_prompt_is_partial_until_populated(byte_level):
    body = _body("what is the tide")
    job = TokenizeJob(byte_level, "m", CHAT, body, 16, inline_chars=100)
    partial = encode(job)
    assert partial.status == "partial" and partial.keys == b"" and partial.digest == ""
    assert partial.prompt_tokens > 0
    done = encode(TokenizeJob(byte_level, "m", CHAT, body, 16, inline_chars=100, populate=True))
    assert done.status == "ok"
    again = encode(job)
    assert again.status == "ok" and again.keys == done.keys and again.cached_tokens > 0


def test_a_next_turn_reuses_the_cached_turns(byte_level):
    first = _body("what is the tide", "the tide is high")
    encode(TokenizeJob(byte_level, "m", CHAT, first, 16, inline_chars=1 << 20))
    second = _body("what is the tide", "the tide is high", "and the river")
    result = encode(TokenizeJob(byte_level, "m", CHAT, second, 16, inline_chars=200))
    ids = _whole(byte_level, second)
    assert result.status == "ok" and BlockKeys.unpack(result.keys) == BlockKeys.of("m", 16, ids)
    assert result.cached_tokens > len(ids) // 2 and result.encoded_tokens < len(ids) // 2


def test_a_partial_keys_the_cached_prefix_only(byte_level):
    encode(TokenizeJob(byte_level, "m", CHAT, _body("q"), 16, inline_chars=1 << 20))
    long = _body("q", "a", "storm " * 400)
    result = encode(TokenizeJob(byte_level, "m", CHAT, long, 16, inline_chars=100))
    ids = _whole(byte_level, long)
    assert result.status == "partial" and result.keys
    keys = BlockKeys.unpack(result.keys)
    assert keys == BlockKeys.of("m", 16, ids)[:len(keys)]
    assert abs(result.prompt_tokens - len(ids)) < len(ids) // 2


def test_the_inline_bound_is_inclusive(byte_level):
    tokenizer = LocalTokenizer(byte_level)
    body = _body("q")
    size = len(tokenizer.text(json.loads(body))[0])
    assert tokenizer.result(TokenizeJob(byte_level, "m", CHAT, body, 16,
                                        inline_chars=size)).status == "ok"
    fresh = LocalTokenizer(byte_level)
    assert fresh.result(TokenizeJob(byte_level, "m", CHAT, body, 16,
                                    inline_chars=size - 1)).status == "partial"


def test_a_completion_is_its_prompt(byte_level, metaspace):
    body = json.dumps({"model": "m", "prompt": "the river " * 5,
                       "add_special_tokens": True}).encode()
    for files in (byte_level, metaspace):
        result = encode(TokenizeJob(files, "m", "/v1/completions", body, 4))
        assert result.status == "ok" and result.prompt_tokens == len(_whole(files, body))
    with_bos = encode(TokenizeJob(metaspace, "m", "/v1/completions", body, 4))
    assert with_bos.prompt_tokens == len(_whole(metaspace, body))


@pytest.mark.parametrize("path, body, status", [
    (CHAT, b'{"messages": [{"role": "user", "content": [{"type": "text", "text": "x"}]}]}',
     "unsupported"),
    ("/v1/completions", b'{"prompt": "x", "add_special_tokens": "no"}', "unsupported"),
    ("/v1/completions", b'{"prompt": ["a"]}', "none"), (CHAT, b"[1]", "none"),
    (CHAT, b"not json", "none"), ("/v1/embeddings", b'{"input": "x"}', "none"),
])
def test_what_it_cannot_do_is_answered_never_raised(byte_level, path, body, status):
    result = encode(TokenizeJob(byte_level, "m", path, body, 16))
    assert result.status == status and "x" not in result.detail.split()
    assert result.detail or status == "none"


def test_a_failure_is_an_error_naming_no_text(byte_level, monkeypatch):
    def broken(self, body):
        raise RuntimeError("secret prompt text")

    monkeypatch.setattr(LocalTokenizer, "text", broken)
    result = encode(TokenizeJob(byte_level, "m", CHAT, _body("q"), 16))
    assert result.status == "error" and result.detail == "RuntimeError"


def test_a_template_that_raises_is_an_error(metaspace):
    body = json.dumps({"messages": [{"role": "tool", "content": "x"}]}).encode()
    assert encode(TokenizeJob(metaspace, "m", CHAT, body, 16)).status == "error"


def test_files_without_a_template_are_unsupported_for_a_chat(byte_level, tmp_path):
    import dataclasses

    bare = dataclasses.replace(byte_level, config="")
    assert encode(TokenizeJob(bare, "m", CHAT, _body("q"), 16)).status == "unsupported"


def test_metaspace_splicing_is_caught_by_the_self_check(metaspace):
    tokenizer = LocalTokenizer(metaspace)
    turns = ["what is the tide", "the tide is high", "and the river", "a storm"]
    for count in range(1, len(turns) + 1):
        body = _body(*turns[:count], system=False)
        result = tokenizer.result(TokenizeJob(metaspace, "m", CHAT, body, 4,
                                              inline_chars=1 << 20))
        assert result.status == "ok"
        assert result.digest == TokenizeResult.digest_of(_whole(metaspace, body))
    assert not tokenizer.store.splicing


def test_byte_level_splicing_passes_its_self_check(byte_level):
    tokenizer = LocalTokenizer(byte_level)
    turns = ["q one", "a one", "q two", "a two", "q three"]
    for count in range(1, len(turns) + 1):
        tokenizer.result(TokenizeJob(byte_level, "m", CHAT, _body(*turns[:count]), 16,
                                     inline_chars=1 << 20))
    assert tokenizer.store.splicing and len(tokenizer.store) > 0


def test_two_models_on_one_file_set_share_a_store_but_not_keys(byte_level):
    encode(TokenizeJob(byte_level, "a", CHAT, _body("q"), 16, inline_chars=1 << 20))
    other = encode(TokenizeJob(byte_level, "b", CHAT, _body("q"), 16, inline_chars=1 << 20))
    first = encode(TokenizeJob(byte_level, "a", CHAT, _body("q"), 16, inline_chars=1 << 20))
    assert other.cached_tokens > 0 and other.keys != first.keys
    assert len(local._Lane.held) == 1


def test_a_lane_keeps_its_two_latest_file_sets(byte_level, metaspace):
    import dataclasses

    third = dataclasses.replace(byte_level, fingerprint="0" * 16)
    for files in (byte_level, metaspace, third):
        local.warm(files)
    assert list(local._Lane.held) == [metaspace.fingerprint, third.fingerprint]


def test_a_lane_process_loop_answers_each_job_in_order(byte_level):
    """``serve()``, run here (a thread stands in for the lane's process): it dials back with
    its secret, answers a warm-up and each job in order, and ends when the routing process
    hangs up."""
    import pickle
    import socket
    import struct
    import threading

    listener = socket.create_server(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    lane = threading.Thread(target=local.serve, args=(port, "s3cret:0"), daemon=True)
    lane.start()
    conn, _ = listener.accept()
    incoming = conn.makefile("rb")
    assert incoming.readline() == b"s3cret:0\n"

    def ask(job):
        data = pickle.dumps(job)
        conn.sendall(struct.pack(">I", len(data)) + data)
        return pickle.loads(incoming.read(struct.unpack(">I", incoming.read(4))[0]))

    assert ask(byte_level) is None  # a warm-up
    first = ask(TokenizeJob(byte_level, "m", CHAT, _body("q"), 16))
    second = ask(TokenizeJob(byte_level, "m", CHAT, b"[1]", 16))
    assert (first.status, second.status) == ("ok", "none")
    incoming.close()
    conn.close()
    lane.join(10)
    listener.close()
    assert not lane.is_alive()


@pytest.mark.parametrize("settings, bos", [({}, True), ({"add_bos_token": False}, False),
                                           ({"add_bos_token": True, "add_eos_token": True},
                                            True)])
def test_a_llama_tokenizer_follows_its_add_bos_token_as_transformers_does(metaspace, tmp_path,
                                                                           settings, bos):
    import dataclasses
    import shutil

    shutil.copy(metaspace.tokenizer, tmp_path / "tokenizer.json")
    with open(metaspace.config, encoding="utf-8") as handle:
        config = json.load(handle)
    config.update(tokenizer_class="LlamaTokenizer", **settings)
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")
    files = dataclasses.replace(metaspace, tokenizer=str(tmp_path / "tokenizer.json"),
                                config=str(tmp_path / "tokenizer_config.json"))
    tokenizer = LocalTokenizer(files)
    ids = tokenizer.ids({"prompt": "the river", "add_special_tokens": True})
    start = tokenizer._tokenizer.token_to_id("<s>")
    assert (ids[0] == start) is bos
    assert (ids[-1] == tokenizer._tokenizer.token_to_id("</s>")) is settings.get(
        "add_eos_token", False)
