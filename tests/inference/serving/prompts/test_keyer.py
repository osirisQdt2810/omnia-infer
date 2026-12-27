"""``PromptKeyer``: the decision table (local, then the engine, then none), shadow sampling (the
first 32, then one in 1024), a mismatch turning local tokenising off, a partial queueing its
populate job, and every outcome counted. The lanes and the engine are scripted stand-ins."""

from __future__ import annotations

import asyncio
import dataclasses
import json

import pytest

from omnia_infer.inference.engines.kv.keys import BlockKeys
from omnia_infer.inference.engines.kv.source import EngineKvEvents
from omnia_infer.inference.serving.prompts.engine import EngineTokenizer
from omnia_infer.inference.serving.prompts.files import TokenizerFiles
from omnia_infer.inference.serving.prompts.keyer import PromptKeyer
from omnia_infer.inference.serving.prompts.local import TokenizeResult
from omnia_infer.inference.serving.routing.request import RouteRequest

FILES = TokenizerFiles("/w", "/w/tokenizer.json", "/w/tokenizer_config.json", "", "f" * 16)
SOURCE = EngineKvEvents("tcp://127.0.0.1:9", "vllm", "", "/tokenize")
CHAT = "/v1/chat/completions"
BODY = json.dumps({"messages": [{"role": "user", "content": "x" * 600}]}).encode()
TOKENS = list(range(40))
REQUEST = RouteRequest(chunks=(9,))


def _ok(tokens=TOKENS, cached=8):
    return TokenizeResult("ok", BlockKeys.packed("m", 16, tokens), len(tokens), cached,
                          len(tokens) - cached, TokenizeResult.digest_of(tokens))


class Pool:
    def __init__(self, *results: TokenizeResult) -> None:
        self.results = list(results)
        self.jobs, self.populated, self.warmed = [], [], []

    def warm(self, files):
        self.warmed.append(files)

    async def submit(self, job, lane_key):
        self.jobs.append((job, lane_key))
        return self.results.pop(0) if len(self.results) > 1 else self.results[0]

    def populate(self, job, lane_key):
        self.populated.append((job, lane_key))


class Engine:
    """The engine's ``/tokenize``: ``tokens`` (None: no answer), each call recorded."""

    def __init__(self, tokens=TOKENS, status=200) -> None:
        self.tokens, self.status, self.calls = tokens, status, 0

    async def send(self, method, path, body, headers):
        self.calls += 1
        content = json.dumps({"tokens": self.tokens}).encode()
        return type("R", (), {"status_code": self.status, "content": content})()


class Meter:
    def __init__(self) -> None:
        self.outcomes, self.counted = [], []

    def tokenized(self, outcome, seconds):
        self.outcomes.append(outcome)

    def tokens(self, cached, encoded):
        self.counted.append((cached, encoded))


async def _keyed(keyer, *, engine=None, body=BODY, path=CHAT, request=REQUEST, meter=None,
                 source=SOURCE):
    meter = meter or Meter()
    out = await keyer.keyed(request, path, body, engine=engine, source=source,
                            block_tokens=16, meter=meter)
    await asyncio.sleep(0)
    await asyncio.gather(*keyer._tasks)
    await asyncio.sleep(0)  # the finished checks leave the set
    return out, meter


async def test_ok_keys_the_request_and_warms_the_lanes():
    pool = Pool(_ok())
    keyer = PromptKeyer("m", FILES, pool, EngineTokenizer())
    assert keyer.local and pool.warmed == [FILES]
    out, meter = await _keyed(keyer, engine=Engine())
    assert out.blocks == BlockKeys.of("m", 16, TOKENS) and out.prompt_tokens == 40
    assert out.block_tokens == 16 and out.chunks == REQUEST.chunks
    assert meter.outcomes == ["local_ok"] and meter.counted == [(8, 32)]
    job, lane = pool.jobs[0]
    assert lane == 9 and job.model == "m" and job.inline_chars == 4096
    assert job.body == BODY  # as it came: the lane reads its /tokenize body


@pytest.mark.parametrize("status, outcome", [("busy", "local_busy"),
                                             ("timeout", "local_timeout"),
                                             ("broken", "local_error")])
async def test_a_lane_that_cannot_answer_leaves_it_approximate(status, outcome):
    engine = Engine()
    keyer = PromptKeyer("m", FILES, Pool(TokenizeResult(status)), EngineTokenizer())
    out, meter = await _keyed(keyer, engine=engine)
    assert out is REQUEST and meter.outcomes == [outcome] and engine.calls == 0


@pytest.mark.parametrize("status", ["unsupported", "error"])
async def test_what_a_lane_cannot_render_goes_to_the_engine(status):
    engine = Engine()
    keyer = PromptKeyer("m", FILES, Pool(TokenizeResult(status)), EngineTokenizer())
    out, meter = await _keyed(keyer, engine=engine)
    assert meter.outcomes == ["local_unsupported", "ok"] and engine.calls == 1
    assert out.blocks == BlockKeys.of("m", 16, TOKENS)


async def test_without_an_engine_an_unsupported_prompt_stays_approximate():
    keyer = PromptKeyer("m", FILES, Pool(TokenizeResult("unsupported")), EngineTokenizer())
    out, _meter = await _keyed(keyer, engine=None, source=None)
    assert out is REQUEST


async def test_a_partial_keys_its_prefix_and_queues_populate():
    prefix = BlockKeys.of("m", 16, TOKENS[:32])
    pool = Pool(TokenizeResult("partial", BlockKeys.packed("m", 16, TOKENS[:32]), 900, 32, 0))
    keyer = PromptKeyer("m", FILES, pool, EngineTokenizer())
    engine = Engine()
    out, meter = await _keyed(keyer, engine=engine)
    assert out.blocks == prefix and out.prompt_tokens == 900
    assert meter.outcomes == ["local_partial"] and engine.calls == 0  # never shadowed
    (job, lane), = pool.populated
    assert job.populate and lane == 9


async def test_a_partial_with_nothing_cached_stays_approximate_but_populates():
    pool = Pool(TokenizeResult("partial", b"", 900, 0, 0))
    out, _meter = await _keyed(PromptKeyer("m", FILES, pool, EngineTokenizer()))
    assert out is REQUEST and len(pool.populated) == 1


async def test_no_files_or_no_lanes_or_turned_off_is_the_engines_path():
    for keyer in (PromptKeyer("m", None, Pool(_ok()), EngineTokenizer()),
                  PromptKeyer("m", FILES, None, EngineTokenizer()),
                  PromptKeyer("m", FILES, Pool(_ok()), EngineTokenizer(), local=False),
                  PromptKeyer.engine_only("m")):
        engine = Engine()
        out, meter = await _keyed(keyer, engine=engine)
        assert not keyer.local and engine.calls == 1 and meter.outcomes == ["ok"]
        assert out.blocks == BlockKeys.of("m", 16, TOKENS)


async def test_token_ids_are_keyed_as_given():
    pool = Pool(_ok())
    engine = Engine()
    body = json.dumps({"prompt": TOKENS}).encode()
    out, meter = await _keyed(PromptKeyer("m", FILES, pool, EngineTokenizer()), engine=engine,
                              body=body, path="/v1/completions")
    assert out.blocks == BlockKeys.of("m", 16, TOKENS) and pool.jobs == [] and engine.calls == 0


async def test_a_body_with_nothing_to_tokenise_is_left_alone():
    engine = Engine()
    out, meter = await _keyed(PromptKeyer("m", FILES, Pool(TokenizeResult("none")),
                                          EngineTokenizer()),
                              body=b'{"input": "x"}', path="/v1/embeddings", engine=engine)
    assert out is REQUEST and meter.outcomes == [] and engine.calls == 0


async def test_the_shadow_samples_the_first_32_then_one_in_1024():
    keyer = PromptKeyer("m", FILES, Pool(_ok()), EngineTokenizer())
    engine = Engine()
    for _ in range(32 + 1024 + 5):
        await _keyed(keyer, engine=engine)
    assert engine.calls == 32 + 1 and keyer.local


async def test_no_shadow_without_an_engine():
    keyer = PromptKeyer("m", FILES, Pool(_ok()), EngineTokenizer())
    await _keyed(keyer, engine=None, source=None)
    assert keyer._sampled == 0


async def test_a_mismatch_turns_local_off_once_and_logs_no_text(caplog):
    keyer = PromptKeyer("m", FILES, Pool(_ok()), EngineTokenizer())
    other = TOKENS[:20] + [999] + TOKENS[21:]
    engine = Engine(tokens=other)
    _out, meter = await _keyed(keyer, engine=engine)
    assert not keyer.local and meter.outcomes == ["local_ok", "local_mismatch"]
    assert "from block 1" in caplog.text and "x" * 10 not in caplog.text
    out, meter = await _keyed(keyer, engine=engine)
    assert meter.outcomes == ["ok"] and out.blocks == BlockKeys.of("m", 16, other)


async def test_a_shadow_with_no_answer_changes_nothing():
    keyer = PromptKeyer("m", FILES, Pool(_ok()), EngineTokenizer())
    await _keyed(keyer, engine=Engine(status=500))
    assert keyer.local


async def test_close_cancels_the_waiting_shadows():
    class Slow(Engine):
        async def send(self, *args):
            await asyncio.sleep(60)

    keyer = PromptKeyer("m", FILES, Pool(_ok()), EngineTokenizer())
    await keyer.keyed(REQUEST, CHAT, BODY, engine=Slow(), source=SOURCE, block_tokens=16,
                      meter=Meter())
    (task,) = keyer._tasks
    keyer.close()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_a_lane_without_a_chunk_uses_lane_zero():
    pool = Pool(_ok())
    await _keyed(PromptKeyer("m", FILES, pool, EngineTokenizer()),
                 request=dataclasses.replace(REQUEST, chunks=()))
    assert pool.jobs[0][1] == 0


async def test_one_shadow_check_at_a_time():
    """A result met while a check runs is neither checked nor counted: a burst never sends the
    engine a burst of calls."""
    class Held(Engine):
        def __init__(self):
            super().__init__()
            self.gate = asyncio.Event()

        async def send(self, *args):
            self.calls += 1
            await self.gate.wait()
            return await super().send(*args)

    keyer = PromptKeyer("m", FILES, Pool(_ok()), EngineTokenizer())
    engine = Held()
    for _ in range(5):
        await keyer.keyed(REQUEST, CHAT, BODY, engine=engine, source=SOURCE, block_tokens=16,
                          meter=Meter())
        await asyncio.sleep(0)
    assert engine.calls == 1 and keyer._sampled == 1
    engine.gate.set()
    await asyncio.gather(*keyer._tasks)


async def test_keys_from_a_tokenizer_turned_off_while_the_job_waited_are_dropped():
    """A shadow check that finds a mismatch while another request's job is in its lane: that
    request's local keys are not used (the engine is asked instead)."""
    engine = Engine()

    class Turning(Pool):
        async def submit(self, job, lane_key):
            keyer._local = False  # an earlier shadow check's verdict, met mid-wait
            return await super().submit(job, lane_key)

    keyer = PromptKeyer("m", FILES, Turning(_ok(tokens=[7] * 40)), EngineTokenizer())
    out, meter = await _keyed(keyer, engine=engine)
    assert meter.outcomes == ["ok"] and engine.calls == 1
    assert out.blocks == BlockKeys.of("m", 16, TOKENS)
