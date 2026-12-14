"""``NativeKvIndex``: the Rust index behind the ``BlockIndex`` surface (D43): which index a pool
gets, the clock passed as ``now``, its runs read back, its block sizes agreed. The adapter is
exercised over a stand-in module wherever the wheel is missing, and over the wheel where it is
installed."""

from __future__ import annotations

import logging

import pytest

from omnia_infer.core.native import NativeKv
from omnia_infer.inference.serving.replicas.native_kv import NativeKvIndex
from omnia_infer.inference.serving.routing.kv_index import GPU, KvBlockIndex, ReplicaBlocks


class _Clock:
    now = 100.0

    def __call__(self) -> float:
        return self.now


class _StandIn:
    """``omnia_infer_kv.KvIndex``'s surface over the Python oracle: ``now`` given each call."""

    def __init__(self, capacity, speculative_capacity, speculative_seconds) -> None:
        self.now = 0.0
        self.index = KvBlockIndex(lambda: self.now, capacity=capacity,
                                  speculative_capacity=speculative_capacity,
                                  speculative_seconds=speculative_seconds)
        for name in ("reset", "stored", "removed", "cleared", "any_live", "stream"):
            setattr(self, name, getattr(self.index, name))

    def __len__(self) -> int:
        return len(self.index)

    def speculate(self, key, blocks, now):
        self.now = now
        self.index.speculate(key, blocks)

    def run(self, key, blocks, now):
        self.now = now
        return self.index.run(key, blocks)

    def live(self, keys):
        assert isinstance(keys, list)
        return self.index.live(keys)

    def retain(self, keys):
        assert isinstance(keys, list)
        self.index.retain(keys)

    def size_of(self, key):
        run = self.index.blocks(key)
        return run.block_tokens if run is not None else 0

    def snapshot(self, key):
        run = self.index.blocks(key)
        return None if run is None else (list(run.held.items()), list(run.speculative.items()),
                                         run.live, run.block_tokens)


class _Module:
    KvIndex = _StandIn


@pytest.fixture(params=["stand-in", "wheel"])
def module(request):
    if request.param == "wheel":
        return pytest.importorskip(NativeKv.MODULE)
    return _Module


def test_a_pool_gets_the_native_index_only_when_it_loads(monkeypatch):
    monkeypatch.setattr(NativeKv, "load", classmethod(lambda cls: None))
    assert type(NativeKvIndex.create()) is KvBlockIndex
    monkeypatch.setattr(NativeKv, "load", classmethod(lambda cls: _Module))
    assert type(NativeKvIndex.create()) is NativeKvIndex


def test_the_clock_is_passed_as_now(module):
    clock = _Clock()
    index = NativeKvIndex(module, clock, speculative_seconds=10.0)
    index.reset("r/1", 16)
    index.speculate("r/1", [1, 2])
    assert index.run("r/1", [1, 2, 3]) == (2, 2.0)
    clock.now += 10.0
    assert index.run("r/1", [1, 2]) == (0, 0.0)


def test_a_run_reads_back_as_replica_blocks(module):
    index = NativeKvIndex(module, _Clock(), capacity=2)
    assert index.blocks("r/1") is None
    index.reset("r/1", 16)
    index.stored("r/1", [1, 2, 3], GPU)
    index.speculate("r/1", [4])
    index.removed("r/1", [9], GPU)
    run = index.blocks("r/1")
    assert isinstance(run, ReplicaBlocks) and list(run.held.items()) == [(2, 2), (3, 2)]
    assert run.speculative == {4: 110.0} and run.live and run.block_tokens == 16
    assert len(index) == 2 and index.any_live() and index.stream("r/1") == 16
    index.cleared("r/1")
    assert len(index) == 0


def test_runs_are_kept_and_read_by_any_collection(module):
    index = NativeKvIndex(module, _Clock())
    index.reset("a/1", 16)
    index.reset("b/1", 16)
    assert index.live({"a/1", "b/1"}) and not index.live(set())
    index.retain({"b/1"})
    assert index.blocks("a/1") is None and index.live(("b/1",))


def test_block_sizes_agree_or_are_said_once(module, caplog):
    index = NativeKvIndex(module, _Clock())
    index.reset("a/1", 16)
    index.reset("b/1", 32)
    assert index.block_tokens(["a/1"]) == 16 and index.block_tokens(["a/1", "c/1"]) is None
    with caplog.at_level(logging.WARNING):
        assert index.block_tokens(["a/1", "b/1"]) is None
        assert index.block_tokens(["a/1", "b/1"]) is None
    assert caplog.text.count("different KV block sizes") == 1
