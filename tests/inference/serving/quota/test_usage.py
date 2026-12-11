"""What a reply used: its ``usage`` when reported (JSON, or a stream's last events), else an
estimate; a tap counts events split across chunks and closes once."""

from __future__ import annotations

import json

from omnia_infer.inference.serving.quota import Usage, UsageTap


class FakeAdmission:
    def __init__(self) -> None:
        self.ended: list = []

    def end(self, usage) -> None:
        self.ended.append(usage)


def _event(data) -> bytes:
    return b"data: " + (data if isinstance(data, bytes) else json.dumps(data).encode()) + \
        b"\n\n"


def _stream(n: int, last_usage=None, *, usage_in_last_chunk: bool = False) -> bytes:
    chunks = [_event({"choices": [{"delta": {"content": "x"}}], "usage": None})
              for _ in range(n)]
    if last_usage is not None and usage_in_last_chunk:  # llama.cpp: usage with the last delta
        chunks[-1] = _event({"choices": [{"finish_reason": "stop"}], "usage": last_usage,
                             "timings": {"n": 1}})
    elif last_usage is not None:  # vLLM: a last chunk with no choices
        chunks.append(_event({"choices": [], "usage": last_usage}))
    return b"".join(chunks) + _event(b"[DONE]")


def test_a_json_reply_s_usage_is_read():
    body = json.dumps({"usage": {"prompt_tokens": 12, "completion_tokens": 5,
                                 "total_tokens": 17}}).encode()
    assert UsageTap.of_body(body, 400) == Usage(12, 5)
    embeddings = json.dumps({"usage": {"prompt_tokens": 8, "total_tokens": 8}}).encode()
    assert UsageTap.of_body(embeddings, 400) == Usage(8, 0)


def test_a_reply_without_usage_is_estimated():
    for body in (b"", b"not json", b"[]", json.dumps({"usage": {"prompt_tokens": "x"}}).encode(),
                 json.dumps({"usage": None}).encode()):
        assert UsageTap.of_body(body, 401) == Usage(100, 0, estimated=True)


def test_a_stream_s_final_usage_is_read_vllm_and_llama_cpp_style():
    usage = {"prompt_tokens": 30, "completion_tokens": 7}
    for raw in (_stream(7, usage), _stream(7, usage, usage_in_last_chunk=True)):
        admission = FakeAdmission()
        tap = UsageTap(admission, 1000)
        tap.feed(raw)
        tap.close()
        assert admission.ended == [Usage(30, 7)]


def test_a_stream_without_usage_counts_its_events():
    admission = FakeAdmission()
    tap = UsageTap(admission, 200)
    for chunk in (_stream(9)[i:i + 7] for i in range(0, len(_stream(9)), 7)):
        tap.feed(chunk)
    tap.close()
    assert admission.ended == [Usage(50, 9, estimated=True)]


def test_a_one_byte_per_chunk_stream_counts_every_event():
    raw = _stream(5)
    tap = UsageTap(FakeAdmission(), 0)
    for i in range(len(raw)):
        tap.feed(raw[i:i + 1])
    assert tap.events == 6 and tap.usage() == Usage(0, 5, estimated=True)


def test_an_event_split_across_chunks_is_counted_once():
    tap = UsageTap(FakeAdmission(), 0)
    tap.feed(b"da")
    tap.feed(b"ta: 1\n\nda")
    tap.feed(b"ta: 2\n\n")
    assert tap.events == 2


def test_close_ends_the_admission_once():
    admission = FakeAdmission()
    tap = UsageTap(admission, 0)
    tap.close()
    tap.close()
    assert len(admission.ended) == 1


def test_only_the_tail_is_kept():
    tap = UsageTap(FakeAdmission(), 0)
    tap.feed(b"x" * (UsageTap.TAIL_BYTES * 3))
    assert len(tap._tail) == UsageTap.TAIL_BYTES
