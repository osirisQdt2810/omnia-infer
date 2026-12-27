"""Precise routing against the approximate one (D25), deterministically: two replicas, each a
fake engine prefix cache (``FakePrefixCache``) publishing vLLM's KV events, read by the agent's
own stream reader (``KvStream``) and applied by ``KvFeed`` to the index of a ``RouteChooser`` with
the default profile, as each request is served; every prompt tokenised as the fake engine does.
No clock, no socket and no scheduling: the same input gives the same answer on every runner.

A scripted case shows the mechanism (a group's copy surviving uneven eviction on one replica
only is found by the engines' index, missed by the router's memory). A seeded workload (16
shared-prefix groups mixed 1:1 with flusher prompts, 8 in flight) shows precise routing is
never worse; how much better it is depends on live dynamics this simulation does not have, and
is measured on real engines (architecture §6.13)."""

from __future__ import annotations

import collections
import json
import random

from omnia_infer.core.home.tables import RoutingSettings
from omnia_infer.inference.agents.kv_relay import KvRun, KvStream
from omnia_infer.inference.engines.kv.keys import BlockKeys
from omnia_infer.inference.engines.kv.source import EngineKvEvents
from omnia_infer.inference.serving.kv_feed import KvFeed
from omnia_infer.inference.serving.routing import ReplicaCount, RouteChooser, RouteRequest
from omnia_infer.inference.serving.routing.table.routes import (
    AdmissionLimits,
    ModelRoutes,
    RouteProfile,
    RouteReplica,
    RouteState,
)
from omnia_infer.server.bootstrap.commands.node.fake_cache import FakePrefixCache
from omnia_infer.server.bootstrap.commands.node.fake_engine import FakeEngineServer

SEEDS = range(5)
REQUESTS = 600
IN_FLIGHT = 8
SLOTS = 4
GROUPS = 16
#: Characters of a group's shared prompt, and of a flusher (the fake tokenizer: 4 a token).
GROUP_CHARS = 2048
FLUSH_CHARS = 1024
BLOCK = 16
MODEL = "m"
#: Blocks each replica's cache holds: a few groups beside the flushers' churn; and room for all.
TIGHT = 250
ROOMY = 4096
KEYS = ("r0/1", "r1/1")


class Meter:
    def routed(self, reason): ...

    def prefix_chunks(self, matched, missed): ...

    def prefix_blocks(self, matched, missed): ...

    def saturated(self, action): ...


class _Keying:
    def tokenized(self, outcome, seconds):
        assert outcome == "local_ok", outcome

    def tokens(self, cached, encoded): ...


class Publisher:
    """The engine's PUB socket, as the agent hears it: every batch in order."""

    def __init__(self) -> None:
        self.sent: list[list[bytes]] = []

    async def publish(self, frames) -> bool:
        self.sent.append(list(frames))
        return True


def _bodies(seed: int) -> list[bytes]:
    rng = random.Random(seed)
    prefixes = [f"group {g} " + "".join(random.Random(g).choice("abcdefgh")
                                         for _ in range(GROUP_CHARS)) for g in range(GROUPS)]
    bodies = []
    for n in range(REQUESTS):
        if n % 2:
            text = f"flush {seed}-{n} " + "".join(rng.choice("ijklmnop")
                                                  for _ in range(FLUSH_CHARS))
            messages = [{"role": "user", "content": text}]
        else:
            messages = [{"role": "system", "content": prefixes[rng.randrange(GROUPS)]},
                        {"role": "user", "content": f"question {seed}-{n}"}]
        bodies.append(json.dumps({"messages": messages, "max_tokens": 1}).encode())
    return bodies


class Cluster:
    """Two replicas' caches, their events relayed into one chooser's index as each is served."""

    def __init__(self, blocks: int, precise: bool, local=None) -> None:
        """``local``: ``(engine tokenizer, keyer)``: the engines tokenise with a real tokenizer
        and the router keys prompts in its own lanes (0.19); else the fake tokenizer, keyed
        from the engine's tokens."""
        self.routes = ModelRoutes(MODEL, "gpu", "text", "vllm", 2,
                                  RouteProfile.of(RoutingSettings()),
                                  AdmissionLimits(SLOTS, 16, 30.0, 300.0),
                                  replicas=tuple(RouteReplica(k, RouteState.READY)
                                                 for k in KEYS))
        self.chooser = RouteChooser(model=MODEL)
        self.feed = KvFeed(lambda: ())
        self.precise = precise
        self.local = local
        self.publishers = [Publisher() for _ in KEYS]
        self.caches = [FakePrefixCache(blocks, BLOCK, p) for p in self.publishers]
        self.streams = [KvStream(KvRun(k.split("/")[0], 1, MODEL,
                                       EngineKvEvents("tcp://127.0.0.1:9", "vllm")))
                        for k in KEYS]

    async def start(self) -> None:
        if self.precise:  # each stream's first batch: a reset, so the runs are live
            for index, cache in enumerate(self.caches):
                cache.clear()
                await self.apply(index)

    async def apply(self, index: int) -> None:
        """Replica ``index``'s events since the last call, relayed and applied."""
        await self.caches[index].flush()
        for frames in self.publishers[index].sent:
            relayed = self.streams[index].read(frames)
            if relayed is not None:
                self.feed.apply(self.chooser.memory.kv, relayed, MODEL)
        self.publishers[index].sent.clear()

    async def send(self, body: bytes, loads: tuple[int, int] = (0, 0)) -> tuple[int, int, int]:
        """``(replica, prompt tokens, cached tokens)`` of one request, the replicas' loads
        as given."""
        counts = {k: ReplicaCount(loads[i], max(0, loads[i] - SLOTS))
                  for i, k in enumerate(KEYS)}
        request = RouteRequest.of(body, {})
        if self.local is not None:
            engine, keyer = self.local
            tokens = engine.ids({**json.loads(body), "add_special_tokens": False})
            request = await keyer.keyed(request, "/v1/chat/completions", body, engine=None,
                                        source=None, block_tokens=BLOCK, meter=_Keying())
            assert request.blocks == BlockKeys.of(MODEL, BLOCK, tokens)  # exact, every time
        else:
            tokens = FakeEngineServer.tokens_of(json.loads(body))
            if self.precise:
                request = RouteRequest(request.chunks, request.session,
                                       BlockKeys.of(MODEL, BLOCK, tokens), BLOCK, len(tokens))
        index = KEYS.index(self.chooser.choose(self.routes, counts, request, Meter()))
        cached = self.caches[index].serve(tokens)
        if self.precise:
            await self.apply(index)
        return index, len(tokens), cached


def _chat(system: str, user: str) -> bytes:
    return json.dumps({"messages": [{"role": "system", "content": system},
                                    {"role": "user", "content": user}]}).encode()


async def _scenario(precise: bool) -> tuple[int, int]:
    """A group's prompt held by both replicas (a burst spilled it), then flushed out of the
    first one only; asked again with the replicas equally loaded: ``(replica, cached)``."""
    cluster = Cluster(80, precise)
    await cluster.start()
    group = "group 1 " + "".join(random.Random(1).choice("abcdefgh") for _ in range(2048))
    assert (await cluster.send(_chat(group, "a"), (0, 0)))[0] == 0
    assert (await cluster.send(_chat(group, "b"), (9, 0)))[0] == 1  # balanced spills it
    for n in range(8):  # what flushes replica 0, while replica 1 is busier
        flusher = "flush " + "".join(random.Random(100 + n).choice("ijkl") for _ in range(2048))
        assert (await cluster.send(_chat(flusher, ""), (0, 9)))[0] == 0
    replica, _prompt, cached = await cluster.send(_chat(group, "c"), (0, 0))
    return replica, cached


async def test_after_uneven_eviction_precise_routing_finds_the_surviving_copy():
    """The approximate memory still believes the first replica holds the group, and with equal
    loads goes there and prefills it all; the engines' own index knows it was flushed out, and
    sends the request to the copy that survived."""
    approximate, precise = await _scenario(False), await _scenario(True)
    assert approximate == (0, 0)
    assert precise[0] == 1 and precise[1] >= 512


async def _run(seed: int, blocks: int, precise: bool) -> tuple[float, float]:
    """``(hit rate, mean uncached tokens)`` of one seeded run."""
    cluster = Cluster(blocks, precise)
    await cluster.start()
    in_flight: collections.deque[int] = collections.deque()
    prompt = cached = 0
    for body in _bodies(seed):
        if len(in_flight) >= IN_FLIGHT:
            in_flight.popleft()
        loads = collections.Counter(in_flight)
        index, tokens, hit = await cluster.send(body, (loads[0], loads[1]))
        in_flight.append(index)
        prompt += tokens
        cached += hit
    return cached / prompt, (prompt - cached) / REQUESTS


async def test_over_a_seeded_workload_precise_routing_is_never_worse():
    """Over 5 seeds under eviction, and with room for every group: never a lower hit rate nor
    more prefill than the approximate router, on any seed."""
    for blocks in (TIGHT, ROOMY):
        for seed in SEEDS:
            approximate = await _run(seed, blocks, precise=False)
            precise = await _run(seed, blocks, precise=True)
            assert precise[0] >= approximate[0] and precise[1] <= approximate[1], (
                blocks, seed, precise, approximate)


async def test_the_same_seed_gives_the_same_numbers():
    assert _bodies(3) == _bodies(3) and _bodies(3) != _bodies(4)
    assert await _run(1, TIGHT, precise=True) == await _run(1, TIGHT, precise=True)


async def test_keyed_in_the_routing_process_it_routes_as_keyed_from_the_engines_tokens(
        tmp_path):
    """0.19 (D31): the same workload, the engines tokenising with a real tokenizer; keyed in
    the routing process's own lane (the real local pipeline, in process), every request's keys
    are exactly the engine's, so every choice, hit and prefill is the same as keyed from the
    engine's own tokens, on every seed."""
    import pytest

    pytest.importorskip("tokenizers")
    from omnia_infer.inference.serving.prompts import (
        EngineTokenizer,
        LocalTokenizer,
        PromptKeyer,
        TokenizerFiles,
    )
    from tests.fakes.tokenizer_files import InlineLanes, build

    files = TokenizerFiles.of(build("byte_level", tmp_path / "tokenizer"))
    engine = LocalTokenizer(files)

    class EngineTokens(Cluster):
        async def send(self, body, loads=(0, 0)):
            counts = {k: ReplicaCount(loads[i], max(0, loads[i] - SLOTS))
                      for i, k in enumerate(KEYS)}
            tokens = engine.ids({**json.loads(body), "add_special_tokens": False})
            base = RouteRequest.of(body, {})
            request = RouteRequest(base.chunks, base.session, BlockKeys.of(MODEL, BLOCK, tokens),
                                   BLOCK, len(tokens))
            index = KEYS.index(self.chooser.choose(self.routes, counts, request, Meter()))
            cached = self.caches[index].serve(tokens)
            await self.apply(index)
            return index, len(tokens), cached

    for seed in SEEDS:
        runs = []
        for cluster in (EngineTokens(TIGHT, True),
                        Cluster(TIGHT, True, (engine, PromptKeyer(
                            MODEL, files, InlineLanes(), EngineTokenizer())))):
            await cluster.start()
            in_flight: collections.deque[int] = collections.deque()
            out = []
            for body in _bodies(seed)[:200]:
                if len(in_flight) >= IN_FLIGHT:
                    in_flight.popleft()
                loads = collections.Counter(in_flight)
                out.append(await cluster.send(body, (loads[0], loads[1])))
                in_flight.append(out[-1][0])
            runs.append(out)
        assert runs[0] == runs[1]
