"""``FakePrefixCache``: leading-run hits, LRU eviction with the leading blocks kept longest, and
its changes published as vLLM's batches, which the agent's own stream reader keys exactly as
``BlockKeys`` keys the prompt."""

from __future__ import annotations

from omnia_infer.inference.agents.kv_relay import KvRun, KvStream
from omnia_infer.inference.engines.kv.batches import VllmBatchReader
from omnia_infer.inference.engines.kv.keys import BlockKeys
from omnia_infer.inference.engines.kv.source import EngineKvEvents
from omnia_infer.server.bootstrap.commands.node.fake_cache import FakePrefixCache


class Publisher:
    def __init__(self) -> None:
        self.sent = []

    async def publish(self, frames):
        self.sent.append(frames)
        return True


async def test_a_prompt_is_cached_as_a_leading_run_and_published():
    publisher = Publisher()
    cache = FakePrefixCache(8, 4, publisher)
    tokens = list(range(18))  # 4 full blocks; 2 tokens over
    assert cache.serve(tokens) == 0
    assert cache.serve(tokens) == 16
    assert cache.serve(list(range(8)) + [99] * 8) == 8  # shares two blocks
    await cache.flush()
    [frames] = publisher.sent
    stream = KvStream(KvRun("r#1", 1, "m", EngineKvEvents("tcp://127.0.0.1:9", "vllm")))
    relayed = stream.read(frames)
    keys = [BlockKeys.parse(k) for e in relayed.events for k in e.stored.keys]
    assert keys == list(BlockKeys.of("m", 4, tokens)) + list(
        BlockKeys.of("m", 4, list(range(8)) + [99] * 8)[2:])


async def test_eviction_takes_the_least_recent_tail_first_and_is_published():
    publisher = Publisher()
    cache = FakePrefixCache(3, 2, publisher)
    cache.serve([1, 2, 3, 4])
    cache.serve([5, 6, 7, 8])
    assert len(cache.held) == 3
    assert cache.serve([1, 2, 3, 4]) == 2  # its tail block went first
    await cache.flush()
    events = VllmBatchReader().read(publisher.sent[0][2])
    assert [type(e).__name__ for e in events][:3] == ["StoredBlocks", "StoredBlocks",
                                                      "RemovedBlocks"]
    assert [int.from_bytes(f, "big") for f in (publisher.sent[0][1],)] == [0]


async def test_nothing_queued_publishes_nothing_and_a_clear_is_published():
    publisher = Publisher()
    cache = FakePrefixCache(4, 2, publisher)
    await cache.flush()
    cache.serve([1, 2])
    cache.clear()
    await cache.flush()
    assert len(publisher.sent) == 1 and cache.serve([1, 2]) == 0
