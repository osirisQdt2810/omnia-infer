"""``KvFeed``: a batch's runs applied to the index of the pool that runs each, in order; an
unknown run or another node's replica ignored and counted; every kind counted."""

from __future__ import annotations

from types import SimpleNamespace

from omnia_infer.core.telemetry import MetricRegistry
from omnia_infer.inference.engines.kv.events import (
    AllCleared,
    BlocksRemoved,
    BlocksStored,
    KvEvent,
    KvEventBatch,
    Medium,
    ReplicaKvEvents,
)
from omnia_infer.inference.engines.kv.keys import BlockKeys
from omnia_infer.inference.serving.kv_feed import KvFeed
from omnia_infer.inference.serving.metrics import KvMetrics
from omnia_infer.inference.serving.routing import AffinityMemory
from tests.helpers import gpu


def _pool(model, *workers):
    return SimpleNamespace(model_id=model, workers=list(workers),
                           chooser=SimpleNamespace(memory=AffinityMemory()))


def _worker(replica_id, generation, node=""):
    import dataclasses

    return SimpleNamespace(replica_id=replica_id, generation=generation,
                           device=dataclasses.replace(gpu(0), node=node))


def _keys(*ints):
    return tuple(BlockKeys.hex(i) for i in ints)


def _feed(*pools):
    registry = MetricRegistry()
    feed = KvFeed(lambda: pools)
    feed.metrics = KvMetrics(registry, feed.sizes)
    return feed, registry


async def test_each_run_lands_in_its_pools_index_in_order():
    a, b = _pool("a", _worker("a#1", 2)), _pool("b", _worker("b#1", 1))
    feed, registry = _feed(a, b)
    batch = KvEventBatch("cpu", 1, (
        ReplicaKvEvents("a#1", 2, "a", 16, True, 3, (
            KvEvent(stored=BlocksStored(_keys(1, 2, 3), Medium.GPU)),
            KvEvent(removed=BlocksRemoved(_keys(3), Medium.GPU)))),
        ReplicaKvEvents("b#1", 1, "b", 16, True, 0, (
            KvEvent(stored=BlocksStored(_keys(7), Medium.CPU)),
            KvEvent(cleared=AllCleared()))),
    ))
    assert not (await feed.publish(batch)).reregister
    assert a.chooser.memory.kv.run("a#1/2", [1, 2, 3]) == (2, 2.0)
    assert b.chooser.memory.kv.live(["b#1/1"]) and len(b.chooser.memory.kv) == 0
    text = registry.render()
    assert 'omnia_infer_kv_events_total{model="a",kind="stored"} 3.0' in text
    assert 'omnia_infer_kv_events_total{model="a",kind="dropped"} 3.0' in text
    assert 'omnia_infer_kv_events_total{model="b",kind="cleared"} 1.0' in text
    assert 'omnia_infer_kv_index_blocks{model="a"} 2.0' in text


async def test_an_unknown_run_or_another_nodes_replica_is_ignored():
    pool = _pool("a", _worker("a#1", 2, node="gpu-b"))
    feed, registry = _feed(pool)
    stored = (KvEvent(stored=BlocksStored(_keys(1), Medium.GPU)),)
    for run, node in ((ReplicaKvEvents("a#1", 3, "a", 16, True, 0, stored), "gpu-b"),
                      (ReplicaKvEvents("a#1", 2, "a", 16, True, 0, stored), ""),
                      (ReplicaKvEvents("a#1", 2, "a", 16, True, 0, stored), "gpu-c")):
        await feed.publish(KvEventBatch("x", 1, (run,)), node=node)
    assert not pool.chooser.memory.kv.any_live()
    assert 'omnia_infer_kv_events_total{model="a",kind="unknown"} 3.0' in registry.render()
    await feed.publish(KvEventBatch("x", 1, (ReplicaKvEvents("a#1", 2, "a", 16, True, 0,
                                                             stored),)), node="gpu-b")
    assert pool.chooser.memory.kv.run("a#1/2", [1]) == (1, 1.0)


async def test_a_bad_key_starts_the_runs_index_again():
    pool = _pool("a", _worker("a#1", 1))
    feed, _ = _feed(pool)
    good = KvEvent(stored=BlocksStored(_keys(1), Medium.GPU))
    bad = KvEvent(stored=BlocksStored(("xyz",), Medium.GPU))
    await feed.publish(KvEventBatch("x", 1, (ReplicaKvEvents("a#1", 1, "a", 16, True, 0,
                                                             (good, bad)),)))
    assert pool.chooser.memory.kv.live(["a#1/1"]) and len(pool.chooser.memory.kv) == 0


def test_with_no_event_no_family_is_made():
    feed, registry = _feed(_pool("a"))
    assert feed.sizes() == [("a", 0)] and registry.render() == ""


async def test_unknown_runs_are_bounded_and_counted_under_a_known_model(monkeypatch):
    monkeypatch.setattr(KvFeed, "MAX_UNKNOWN", 4)
    feed, registry = _feed(_pool("a"))
    for n in range(10):
        await feed.publish(KvEventBatch("x", 1, (ReplicaKvEvents(f"z#{n}", 1, f"made-up-{n}"),)))
    assert len(feed._unknown) <= 4
    text = registry.render()
    assert "made-up" not in text
    assert 'omnia_infer_kv_events_total{model="",kind="unknown"} 10.0' in text


def test_two_managers_on_one_registry_share_the_kv_metrics():
    from omnia_infer.inference.serving.metrics import ServingMetrics

    metrics = ServingMetrics(MetricRegistry())
    one, two = metrics.kv(lambda: [("a", 2)]), metrics.kv(lambda: [("a", 3), ("b", 1)])
    assert one is two
    one.record("a", "stored", 1)
    assert 'omnia_infer_kv_index_blocks{model="a"} 5.0' in metrics.registry.render()
