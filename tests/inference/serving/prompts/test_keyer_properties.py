"""A prompt's keys are never wrong (seeded, 500 cases): with the real local pipeline behind a lane
that randomly is busy, times out, breaks or cannot render, a random ``inline_chars`` (so
partials and populates happen), and an engine that randomly does not answer, every request's
keys are exactly ``BlockKeys.of(its whole tokens)``, an exact leading prefix of them, or
absent."""

from __future__ import annotations

import asyncio
import json
import random

import pytest

from omnia_infer.inference.engines.kv.keys import BlockKeys
from omnia_infer.inference.engines.kv.source import EngineKvEvents
from omnia_infer.inference.serving.prompts import local
from omnia_infer.inference.serving.prompts.engine import EngineTokenizer
from omnia_infer.inference.serving.prompts.keyer import PromptKeyer
from omnia_infer.inference.serving.prompts.local import LocalTokenizer, TokenizeResult
from omnia_infer.inference.serving.routing.request import RouteRequest

pytest.importorskip("tokenizers")

SOURCE = EngineKvEvents("tcp://127.0.0.1:9", "vllm", "", "/tokenize")
WORDS = ["tide", "river", "storm", "café", "日本語", "the", "of", "a", "<|im_end|>", "\n"]


class FlakyPool:
    def __init__(self, rng: random.Random) -> None:
        self.rng = rng

    def warm(self, files):
        pass

    async def submit(self, job, lane_key):
        roll = self.rng.random()
        if roll < 0.08:
            return TokenizeResult(self.rng.choice(["busy", "timeout", "broken"]))
        if roll < 0.12:
            return TokenizeResult("unsupported")
        return local.encode(job)

    def populate(self, job, lane_key):
        if self.rng.random() < 0.7:
            local.encode(job)


class TruthfulEngine:
    def __init__(self, rng: random.Random, whole) -> None:
        self.rng, self.whole = rng, whole

    async def send(self, method, path, body, headers):
        if self.rng.random() < 0.1:
            raise OSError("no answer")
        tokens = self.whole(json.loads(body))
        return type("R", (), {"status_code": 200,
                              "content": json.dumps({"tokens": tokens}).encode()})()


class Meter:
    def tokenized(self, outcome, seconds):
        assert outcome != "local_mismatch"

    def tokens(self, cached, encoded):
        pass


async def test_keys_are_exact_a_prefix_or_absent(byte_level):
    local._Lane.held.clear()
    rng = random.Random("keyer-properties")
    reference = LocalTokenizer(byte_level)

    def whole(body: dict) -> list[int]:
        text, special = reference.text(body)
        return reference._tokenizer.encode(text, add_special_tokens=special).ids

    keyer = PromptKeyer("m", byte_level, FlakyPool(rng), EngineTokenizer())
    keyer.inline_chars = 0
    engine = TruthfulEngine(rng, whole)
    history: list[dict] = [{"role": "system", "content": "You are helpful. " * 40}]
    kinds = {"exact": 0, "prefix": 0, "absent": 0}
    for _case in range(500):
        if rng.random() < 0.3:
            history = history[:1]
        history = history + [{"role": rng.choice(["user", "assistant"]),
                              "content": " ".join(rng.choice(WORDS)
                                                  for _ in range(rng.randint(1, 30)))}]
        keyer.inline_chars = rng.choice([0, 50, 400, 1 << 20])
        body = json.dumps({"messages": history}).encode()
        out = await keyer.keyed(RouteRequest(chunks=(rng.randrange(1 << 64),)),
                                "/v1/chat/completions", body, engine=engine, source=SOURCE,
                                block_tokens=16, meter=Meter())
        await asyncio.gather(*keyer._tasks)
        asked = json.loads(json.dumps({"messages": history, "add_generation_prompt": True,
                                       "add_special_tokens": False}))
        truth = BlockKeys.of("m", 16, whole(asked))
        if out.blocks == truth and out.blocks:
            kinds["exact"] += 1
        elif out.blocks:
            assert out.blocks == truth[:len(out.blocks)]
            kinds["prefix"] += 1
        else:
            kinds["absent"] += 1
    assert keyer.local and all(kinds.values())
    local._Lane.held.clear()
