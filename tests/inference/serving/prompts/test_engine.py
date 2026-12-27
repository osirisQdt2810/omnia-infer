"""``TokenizeCall`` and ``EngineTokenizer``: what an engine's ``/tokenize`` answer reads as, a
completion's own token ids, and the call within its bound, every outcome counted (the request
bodies themselves are the render vectors, ``tests/contracts/test_kv_vectors.py``)."""

from __future__ import annotations

import asyncio
import json

import pytest

from omnia_infer.inference.engines.kv.keys import BlockKeys
from omnia_infer.inference.engines.kv.source import EngineKvEvents
from omnia_infer.inference.serving.metrics import RefMeter
from omnia_infer.inference.serving.prompts.engine import EngineTokenizer, TokenizeCall

SOURCE = EngineKvEvents("tcp://127.0.0.1:9", "vllm", "", "/tokenize")
CHAT = json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode()


@pytest.mark.parametrize("reply, tokens", [
    (b'{"count": 3, "max_model_len": 4096, "tokens": [1, 2, 3]}', [1, 2, 3]),
    (b'{"tokens": []}', None), (b'{"tokens": [1, -2]}', None),
    (b'{"tokens": [1, 4294967296]}', None), (b'{"tokens": [true]}', None),
    (b'{"tokens": "1 2"}', None), (b"[1, 2]", None), (b"not json", None),
])
def test_an_answer_reads_as_its_tokens(reply, tokens):
    assert TokenizeCall.tokens(reply) == tokens


def test_a_completion_of_token_ids_needs_no_call():
    body = json.dumps({"prompt": [5, 6, 7]}).encode()
    assert TokenizeCall.given_tokens("/v1/completions", body) == [5, 6, 7]
    assert TokenizeCall.given_tokens("/v1/chat/completions", body) is None
    assert TokenizeCall.given_tokens("/v1/completions", b'{"prompt": "x"}') is None
    assert TokenizeCall.body("/v1/completions", b"{" + b" " * (1 << 20) + b"}", "m") is None


class Response:
    def __init__(self, status: int, content: bytes) -> None:
        self.status_code, self.content = status, content


class Worker:
    def __init__(self, answer=None, delay: float = 0.0, fail: bool = False) -> None:
        self.answer, self.delay, self.fail = answer, delay, fail
        self.sent = []

    async def send(self, method, path, body, headers):
        self.sent.append((method, path, json.loads(body)))
        await asyncio.sleep(self.delay)
        if self.fail:
            raise OSError("refused")
        return self.answer


def _outcomes(meter: RefMeter) -> str:
    return meter._metrics.registry.render()


async def test_the_engines_tokens_become_block_keys():
    meter = RefMeter.detached("m")
    worker = Worker(Response(200, json.dumps({"tokens": list(range(40))}).encode()))
    found = await EngineTokenizer().blocks(worker, SOURCE, "/v1/chat/completions", CHAT,
                                           "m", 16, meter)
    assert found == (BlockKeys.of("m", 16, list(range(40))), 40)
    assert worker.sent[0][:2] == ("POST", "/tokenize")
    assert 'omnia_infer_router_tokenize_total{model="m",outcome="ok"} 1.0' in _outcomes(meter)


@pytest.mark.parametrize("worker, outcome", [
    (Worker(Response(200, b'{"tokens": [1]}'), delay=1.0), "timeout"),
    (Worker(fail=True), "error"),
    (Worker(Response(404, b"{}")), "error"),
    (Worker(Response(200, b'{"no": "tokens"}')), "unread"),
], ids=["timeout", "error", "status", "unread"])
async def test_a_bad_answer_leaves_the_route_approximate(worker, outcome, monkeypatch):
    monkeypatch.setattr(EngineTokenizer, "timeout_seconds", 0.05)
    meter = RefMeter.detached("m")
    assert await EngineTokenizer().blocks(worker, SOURCE, "/v1/chat/completions", CHAT, "m",
                                          16, meter) is None
    assert f'outcome="{outcome}"' in _outcomes(meter)


async def test_nothing_to_ask_makes_no_call_and_counts_nothing():
    meter, worker = RefMeter.detached("m"), Worker()
    image = json.dumps({"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "x"}}]}]}).encode()
    assert await EngineTokenizer().blocks(worker, SOURCE, "/v1/chat/completions", image, "m",
                                          16, meter) is None
    no_path = EngineKvEvents("tcp://127.0.0.1:9", "vllm")
    assert await EngineTokenizer().blocks(worker, no_path, "/v1/chat/completions", CHAT, "m",
                                          16, meter) is None
    given = json.dumps({"prompt": list(range(20))}).encode()
    assert await EngineTokenizer().blocks(worker, SOURCE, "/v1/completions", given, "m", 16,
                                          meter) == (BlockKeys.of("m", 16, range(20)), 20)
    assert worker.sent == [] and "omnia_infer_router_tokenize" not in _outcomes(meter)
