"""``KvBlockIndex``: what each run's engine says it holds, its media, speculation and bounds;
every test run on both implementations (D43), and the Rust one checked against the Python
oracle over random operation sequences."""

from __future__ import annotations

import random
import struct

import pytest

from omnia_infer.inference.serving.routing.kv_index import CPU, DISK, GPU, KvBlockIndex
from tests.helpers import KV_IMPLEMENTATIONS, kv_index, kv_keys


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture(params=KV_IMPLEMENTATIONS)
def make(request, monkeypatch):
    """Builds an index of the test's implementation over a fresh clock (``.clock``)."""

    def build(**bounds):
        clock = Clock()
        built = kv_index(request.param, monkeypatch, clock, **bounds)
        built.clock = clock
        return built

    return build


@pytest.fixture
def index(make):
    return make()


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
    index.clock.now += KvBlockIndex.speculative_seconds + 1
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


def test_bounds_drop_the_oldest(make):
    index = make(capacity=3, speculative_capacity=2)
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


def test_the_class_bounds_hold_unless_lowered(make, monkeypatch):
    monkeypatch.setattr(KvBlockIndex, "capacity", 2)
    for index, held in ((make(), 2), (make(capacity=3), 3)):
        index.reset("r/1", 16)
        index.stored("r/1", [1, 2, 3, 4], GPU)
        assert len(index) == held


def test_packed_keys_read_as_their_ints(index):
    index.reset("r/1", 16)
    index.stored("r/1", struct.pack(">2Q", 1, 2), GPU)
    index.speculate("r/1", struct.pack(">Q", 3))
    assert index.run("r/1", struct.pack(">4Q", 1, 2, 3, 4)) == (3, 3.0)
    index.removed("r/1", struct.pack(">Q", 2), GPU)
    assert index.run("r/1", (1, 2)) == (1, 1.0)


def test_a_runs_stream_says_its_block_size_while_it_is_live(index):
    assert index.stream("r/1") is None
    index.reset("r/1", 16)
    assert index.stream("r/1") == 16
    index.reset("r/2", 0)
    assert index.stream("r/2") is None  # live, its size not said yet
    index.stored("r/2", [1], GPU, block_tokens=32)
    assert index.stream("r/2") == 32
    index.retain(["r/2"])
    assert index.stream("r/1") is None


# --- the Rust index against the oracle ----------------------------------------------------------
def _state(index, keys) -> tuple:
    """Everything the index answers about ``keys``' runs, comparable across implementations."""
    out = [len(index), index.any_live(), index.live(keys), index.block_tokens(keys)]
    for key in keys:
        run = index.blocks(key)
        out += [index.stream(key), None if run is None else (
            list(run.held.items()), list(run.speculative.items()), run.live, run.block_tokens)]
    return tuple(out)


def _step(rng: random.Random, index, keys: list[str]):
    """One random operation on ``index``; what it answers."""
    key, kind = rng.choice(keys), rng.random()
    blocks = [rng.randrange(1, 24) for _ in range(rng.randrange(0, 7))]
    if rng.random() < 0.3:
        blocks = struct.pack(f">{len(blocks)}Q", *blocks)
    if kind < 0.08:
        index.reset(key, rng.choice((0, 16, 32)))
    elif kind < 0.35:
        index.stored(key, blocks, rng.randrange(4), rng.choice((0, 0, 16, 32)))
    elif kind < 0.5:
        index.removed(key, blocks, rng.randrange(4))
    elif kind < 0.53:
        index.cleared(key)
    elif kind < 0.7:
        index.speculate(key, blocks)
    elif kind < 0.73:
        index.retain(rng.sample(keys, rng.randrange(len(keys) + 1)))
    elif kind < 0.85:
        index.clock.now += rng.choice((0.5, 1.0, 2.5, 5.0))
    else:
        return index.run(key, blocks)
    return None


def test_the_rust_index_decides_as_the_oracle():
    """5,000 seeded random sequences of operations on a fake clock, with bounds low enough to
    evict: every answer and every run's whole state are identical."""
    bounds = {"capacity": 8, "speculative_capacity": 4, "speculative_seconds": 5.0}
    keys = ["a/1", "b/1", "c/2"]
    rust, python = kv_keys("rust"), kv_keys("python")
    for seed in range(5000):
        native_clock, oracle_clock = Clock(), Clock()
        native = KvBlockIndex(native_clock, keys=rust, **bounds)
        oracle = KvBlockIndex(oracle_clock, keys=python, **bounds)
        native.clock, oracle.clock = native_clock, oracle_clock
        left, right = random.Random(seed), random.Random(seed)
        for _ in range(40):
            assert _step(left, native, keys) == _step(right, oracle, keys), seed
        assert _state(native, keys) == _state(oracle, keys), seed
