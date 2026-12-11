"""``KvBlockIndex``: what each run's engine says it holds, its media, speculation and bounds."""

from __future__ import annotations

import pytest

from omnia_infer.inference.serving.routing.kv_index import CPU, DISK, GPU, KvBlockIndex


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def index():
    clock = Clock()
    built = KvBlockIndex(clock)
    built.clock = clock
    return built


def test_nothing_counts_before_a_reset(index):
    index.stored("r/1", [1, 2], GPU)
    index.speculate("r/1", [1, 2])
    assert index.run("r/1", [1, 2]) == (0, 0.0)
    assert not index.live(["r/1"]) and not index.any_live() and len(index) == 0


def test_the_leading_run_weighs_each_block_by_its_fastest_medium(index):
    index.reset("r/1", 16)
    index.stored("r/1", [1], GPU)
    index.stored("r/1", [2], CPU)
    index.stored("r/1", [3], DISK)
    index.stored("r/1", [5], GPU)  # after a gap: saves nothing
    assert index.run("r/1", [1, 2, 3, 4, 5]) == (3, 1.75)
    index.stored("r/1", [3], CPU)
    assert index.run("r/1", [1, 2, 3]) == (3, 2.0)


def test_a_removal_drops_one_medium_then_the_block(index):
    index.reset("r/1", 16)
    index.stored("r/1", [1], GPU)
    index.stored("r/1", [1], CPU)
    index.removed("r/1", [1, 99], GPU)
    assert index.run("r/1", [1]) == (1, 0.5)
    index.removed("r/1", [1], CPU)
    assert index.run("r/1", [1]) == (0, 0.0) and len(index) == 0


def test_an_unspecified_medium_is_the_gpu(index):
    index.reset("r/1", 16)
    index.stored("r/1", [1], 0)
    assert index.run("r/1", [1]) == (1, 1.0)
    index.removed("r/1", [1], 0)
    assert len(index) == 0


def test_speculation_counts_until_it_expires_or_is_confirmed(index):
    index.reset("r/1", 16)
    index.speculate("r/1", [1, 2])
    assert index.run("r/1", [1, 2]) == (2, 2.0)
    index.stored("r/1", [1], CPU)
    index.clock.now += index.speculative_seconds + 1
    assert index.run("r/1", [1, 2]) == (1, 0.5)  # 1 confirmed on the CPU, 2 expired


def test_cleared_and_reset_drop_everything_of_the_run(index):
    index.reset("r/1", 16)
    index.stored("r/1", [1], GPU)
    index.speculate("r/1", [2])
    index.cleared("r/1")
    assert index.run("r/1", [1]) == (0, 0.0) and index.run("r/1", [2]) == (0, 0.0)
    index.stored("r/1", [1], GPU)
    index.reset("r/1", 16)
    assert index.run("r/1", [1]) == (0, 0.0) and index.live(["r/1"])


def test_bounds_drop_the_oldest(index, monkeypatch):
    monkeypatch.setattr(KvBlockIndex, "capacity", 3)
    monkeypatch.setattr(KvBlockIndex, "speculative_capacity", 2)
    index.reset("r/1", 16)
    index.stored("r/1", [1, 2, 3, 4], GPU)
    assert index.run("r/1", [1]) == (0, 0.0) and index.run("r/1", [2, 3, 4]) == (3, 3.0)
    index.speculate("r/1", [7, 8, 9])
    assert index.run("r/1", [7]) == (0, 0.0) and index.run("r/1", [8, 9]) == (2, 2.0)


def test_block_sizes_must_agree_and_a_run_never_changes_its_own(index):
    index.reset("a/1", 16)
    index.reset("b/1", 16)
    assert index.block_tokens(["a/1", "b/1"]) == 16
    index.reset("b/1", 32)
    assert index.block_tokens(["a/1", "b/1"]) is None
    assert index.block_tokens(["a/1", "c/1"]) is None  # one unknown
    index.reset("c/1", 0)
    index.stored("c/1", [1], GPU, block_tokens=16)  # learnt from its first store
    assert index.block_tokens(["a/1", "c/1"]) == 16
    index.stored("c/1", [2], GPU, block_tokens=32)  # another size: the run starts again
    assert index.run("c/1", [1]) == (0, 0.0) and index.block_tokens(["c/1"]) == 32


def test_retain_keeps_only_the_pools_runs(index):
    index.reset("a/1", 16)
    index.reset("b/1", 16)
    index.retain({"b/1"})
    assert not index.live(["a/1", "b/1"]) and index.live(["b/1"])
    assert index.blocks("a/1") is None and index.blocks("b/1").live
    assert not index.live([])


def test_a_runs_stream_says_its_block_size_while_it_is_live():
    index = KvBlockIndex()
    assert index.stream("r/1") is None
    index.reset("r/1", 16)
    assert index.stream("r/1") == 16
    index.reset("r/2", 0)
    assert index.stream("r/2") is None  # live, its size not said yet
    index.stored("r/2", [1], GPU, block_tokens=32)
    assert index.stream("r/2") == 32
    index.retain(["r/2"])
    assert index.stream("r/1") is None
