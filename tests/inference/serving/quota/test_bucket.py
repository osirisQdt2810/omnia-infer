"""``TokenBucket`` refills continuously, takes whole units, may go into debt; a
``DailyAllowance`` starts again at 00:00 UTC."""

from __future__ import annotations

import math

import pytest

from omnia_infer.inference.serving.quota.bucket import DailyAllowance, TokenBucket


class Clock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def test_a_bucket_starts_full_and_refills_at_its_rate():
    clock = Clock()
    bucket = TokenBucket(60, clock=clock)
    assert bucket.take(100) == 60 and bucket.level() == 0
    clock.now += 2.5
    assert bucket.level() == pytest.approx(2.5)
    assert bucket.take(5) == 2
    clock.now += 1000
    assert bucket.level() == 60


def test_a_charge_may_go_into_debt_and_nothing_is_taken_until_it_refills():
    clock = Clock()
    bucket = TokenBucket(60, clock=clock)
    bucket.charge(90)
    assert bucket.level() == -30 and bucket.take(1) == 0
    assert bucket.seconds_until(1) == pytest.approx(31.0)
    clock.now += 31
    assert bucket.take(1) == 1


def test_give_back_is_capped_and_resize_keeps_the_level_clamped():
    clock = Clock()
    bucket = TokenBucket(60, clock=clock)
    bucket.give_back(10)
    assert bucket.level() == 60
    bucket.take(20)
    bucket.resize(30)
    assert bucket.capacity == 30 and bucket.level() == 30
    bucket.take(30)
    bucket.resize(120)
    assert bucket.level() == 0
    clock.now += 1
    assert bucket.level() == pytest.approx(2.0)
    assert bucket.seconds_until(0) == 0.0


def test_a_bucket_with_no_rate_never_refills():
    bucket = TokenBucket(0, clock=Clock())
    assert bucket.take(1) == 0 and bucket.seconds_until(1) == math.inf


def test_a_daily_allowance_counts_one_utc_day():
    wall = Clock(86400 * 20000 + 3600.0)  # 01:00 UTC
    day = DailyAllowance(100, used=30, wall=wall)
    assert day.day == "2024-10-04" and day.left == 70
    assert day.take(90) == 70 and day.left == 0
    day.charge(10)
    assert day.left == -10 and day.take(1) == 0
    day.give_back(15)
    assert day.left == 5
    assert day.seconds_until_reset() == pytest.approx(23 * 3600)
    wall.now += 23 * 3600
    assert day.day == "2024-10-05" and day.left == 100
    day.give_back(5)
    assert day.used == 0
