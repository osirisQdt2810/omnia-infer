"""The relay's properties over seeded random traffic: the agent's map stays bounded; any chain,
however its blocks are split over events, keys as ``BlockKeys.of`` keys the whole prompt (500
cases each); and eviction mirroring: a ``FakePrefixCache`` of random capacity under random
traffic, through the real ZMTP, relay and feed path, ends with the index holding exactly what
the cache holds."""

from __future__ import annotations

import asyncio
import hashlib
import random
from types import SimpleNamespace

import pytest

from omnia_infer.core.process.loopback_port import LoopbackPort
from omnia_infer.inference.agents.kv_relay import KvKeyer, KvRelay, KvRun
from omnia_infer.inference.engines.kv.batches import StoredBlocks
from omnia_infer.inference.engines.kv.keys import BlockKeys
from omnia_infer.inference.engines.kv.source import EngineKvEvents
from omnia_infer.inference.engines.kv.zmtp import ZmtpPublisher
from omnia_infer.inference.serving.kv_feed import KvFeed
from omnia_infer.inference.serving.routing import AffinityMemory
from omnia_infer.server.bootstrap.commands.node.fake_cache import FakePrefixCache
from tests.helpers import gpu

pytestmark = pytest.mark.timeout(120)
CASES = 500
MODEL = "m"


def _h(i) -> bytes:
    return hashlib.sha256(repr(i).encode()).digest()


def test_any_split_chain_keys_as_the_whole_prompt_and_the_map_stays_bounded(monkeypatch):
    monkeypatch.setattr(KvKeyer, "capacity", 64)
    rng = random.Random(1)
    keyer = KvKeyer(MODEL)
    for case in range(CASES):
        size = rng.choice((1, 2, 4, 16))
        blocks = rng.randint(1, 12)
        tokens = [rng.randrange(2 ** 32) for _ in range(blocks * size)]
        cuts = sorted(rng.sample(range(1, blocks), rng.randint(0, blocks - 1))) \
            if blocks > 1 else []
        keys, parent = [], None
        for start, end in zip([0, *cuts], [*cuts, blocks], strict=True):
            hashes = tuple(_h((case, i)) for i in range(start, end))
            events, dropped, _ = keyer.key([StoredBlocks(hashes, parent, tuple(
                tokens[start * size:end * size]), size)])
            assert dropped == 0
            keys += [BlockKeys.parse(k) for e in events for k in e.stored.keys]
            parent = hashes[-1]
        assert keys == list(BlockKeys.of(MODEL, size, tokens))
        assert len(keyer) <= 64


async def _mirror(seed: int) -> None:
    rng = random.Random(seed)
    port = LoopbackPort.any_free()
    publisher = ZmtpPublisher("127.0.0.1", port)
    cache = FakePrefixCache(rng.randint(4, 40), 4, publisher)
    worker = SimpleNamespace(replica_id="r#1", generation=1, device=gpu(0))
    pool = SimpleNamespace(model_id=MODEL, workers=[worker],
                           chooser=SimpleNamespace(memory=AffinityMemory()))
    run = KvRun("r#1", 1, MODEL, EngineKvEvents(f"tcp://127.0.0.1:{port}", "vllm"))
    task = asyncio.ensure_future(KvRelay(lambda: [run], KvFeed(lambda: [pool]).publish).run())
    publisher.start()
    kv = pool.chooser.memory.kv
    try:
        await asyncio.wait_for(publisher.subscribed(), 5)
        cache.clear()  # the first batch: its reset makes the run live
        await cache.flush()
        prompts = [[rng.randrange(50) for _ in range(rng.randint(4, 40))] for _ in range(8)]
        for _ in range(rng.randint(5, 60)):
            prompt = rng.choice(prompts)
            cache.serve(prompt + [rng.randrange(50) for _ in range(rng.randint(0, 9))])
            await cache.flush()
        expected = set()
        for prompt in prompts:  # the keys of every block the cache holds, by its chains
            for hashed, key in zip(cache.hashes(prompt), BlockKeys.of(MODEL, 4, prompt),
                                   strict=False):
                if hashed in cache.held:
                    expected.add(key)
        for _ in range(400):
            run_blocks = kv.blocks("r#1/1")
            if run_blocks is not None and len(run_blocks.held) == len(cache.held) \
                    and expected <= set(run_blocks.held):
                break
            await asyncio.sleep(0.005)
        assert len(kv.blocks("r#1/1").held) == len(cache.held)
        assert expected <= set(kv.blocks("r#1/1").held)
    finally:
        await publisher.aclose()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("seed", range(10))
async def test_the_index_mirrors_the_engines_cache_after_eviction(seed):
    await _mirror(seed)
