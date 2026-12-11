"""``KvBlockIndex``'s properties over seeded random event streams (500 cases): its bounds, a
removed block never counted but speculatively within its time to live, a reset run empty until
a store, a run never longer than its blocks, and with no overflow the same run as an oracle over
a reference set."""

from __future__ import annotations

import random

import pytest

from omnia_infer.inference.serving.routing.kv_index import CPU, DISK, GPU, KvBlockIndex

CASES = 500


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def _case(rng: random.Random, index: KvBlockIndex, clock: Clock):
    """Random events on one run; the reference: block -> media, and speculative expiries."""
    media: dict[int, set[int]] = {}
    speculative: dict[int, float] = {}
    index.reset("r/1", 16)
    for _ in range(rng.randint(1, 60)):
        roll = rng.random()
        blocks = [rng.randrange(12) for _ in range(rng.randint(1, 5))]
        medium = rng.choice((GPU, CPU, DISK))
        if roll < 0.4:
            index.stored("r/1", blocks, medium)
            for b in blocks:
                media.setdefault(b, set()).add(medium)
                speculative.pop(b, None)
        elif roll < 0.6:
            index.removed("r/1", blocks, medium)
            for b in blocks:
                if b in media:
                    media[b].discard(medium)
                    if not media[b]:
                        del media[b]
        elif roll < 0.75:
            index.speculate("r/1", blocks)
            for b in blocks:
                if b not in media:
                    speculative[b] = clock.now + index.speculative_seconds
        elif roll < 0.8:
            index.cleared("r/1")
            media.clear()
            speculative.clear()
        else:
            clock.now += rng.choice((0.5, 3.0, 11.0))
    return media, speculative


def _oracle(media, speculative, now, blocks) -> tuple[int, float]:
    weights = {GPU: 1.0, CPU: 0.5, DISK: 0.25}
    count, value = 0, 0.0
    for b in blocks:
        if b in media:
            value += max(weights[m] for m in media[b])
        elif speculative.get(b, -1.0) > now:
            value += 1.0
        else:
            break
        count += 1
    return count, value


@pytest.mark.parametrize("seed", range(5))
def test_with_no_overflow_the_run_is_the_oracles(seed):
    rng = random.Random(seed)
    for _ in range(CASES // 5):
        clock = Clock()
        index = KvBlockIndex(clock)
        media, speculative = _case(rng, index, clock)
        blocks = [rng.randrange(12) for _ in range(rng.randint(0, 8))]
        assert index.run("r/1", blocks) == _oracle(media, speculative, clock.now, blocks)
        assert index.run("r/1", blocks)[0] <= len(blocks)


def test_bounds_hold_and_a_reset_run_is_empty(monkeypatch):
    monkeypatch.setattr(KvBlockIndex, "capacity", 8)
    monkeypatch.setattr(KvBlockIndex, "speculative_capacity", 4)
    rng = random.Random(99)
    for _ in range(CASES):
        clock = Clock()
        index = KvBlockIndex(clock)
        _case(rng, index, clock)
        held = index.blocks("r/1")
        assert len(held.held) <= 8 and len(held.speculative) <= 4
        index.reset("r/1", 16)
        assert index.run("r/1", list(range(12))) == (0, 0.0)


def test_a_block_removed_from_every_medium_counts_only_speculatively():
    rng = random.Random(5)
    for _ in range(CASES):
        clock = Clock()
        index = KvBlockIndex(clock)
        index.reset("r/1", 16)
        block = rng.randrange(100)
        held = [rng.choice((GPU, CPU, DISK)) for _ in range(rng.randint(1, 3))]
        for medium in held:
            index.stored("r/1", [block], medium)
        speculated = rng.random() < 0.5
        for medium in set(held):
            index.removed("r/1", [block], medium)
        if speculated:
            index.speculate("r/1", [block])
        clock.now += rng.choice((1.0, 20.0))
        expect = speculated and clock.now < index.speculative_seconds
        assert index.run("r/1", [block]) == ((1, 1.0) if expect else (0, 0.0))
