"""The allowances a tenant's limits are counted in (D24).

Holds: ``TokenBucket`` (so many a minute, refilled continuously on the monotonic clock; it may
go into debt) and ``DailyAllowance`` (so many a UTC day, read on the wall clock).
"""

from __future__ import annotations

import datetime
import math
import time
from typing import Callable

_DAY_SECONDS = 86400.0


class TokenBucket:
    """``per_minute`` units a minute: full, it holds one minute's worth (all of it may be taken
    at once); it refills at ``per_minute / 60`` a second. A charge may take it below 0 (a debt:
    nothing more is taken until it refills)."""

    def __init__(self, per_minute: int, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self.capacity = float(per_minute)
        self._rate = per_minute / 60.0
        self._level = self.capacity
        self._at = clock()

    def level(self) -> float:
        """What it holds now (below 0: in debt)."""
        now = self._clock()
        if now > self._at:
            self._level = min(self.capacity, self._level + (now - self._at) * self._rate)
        self._at = max(self._at, now)
        return self._level

    def take(self, want: int) -> int:
        """Up to ``want`` whole units, never more than it holds: what was taken."""
        taken = max(0, min(want, math.floor(self.level())))
        self._level -= taken
        return taken

    def charge(self, amount: float) -> None:
        """Take ``amount`` whatever it holds (it may go into debt)."""
        self.level()
        self._level -= amount

    def give_back(self, amount: float) -> None:
        """Return ``amount`` unused; never above its capacity."""
        self._level = min(self.capacity, self.level() + amount)

    def seconds_until(self, need: float) -> float:
        """Seconds until it holds ``need``; 0 when it does now."""
        short = need - self.level()
        if short <= 0:
            return 0.0
        return short / self._rate if self._rate > 0 else math.inf

    def resize(self, per_minute: int) -> None:
        """A new limit: what it holds is kept, never above the new capacity."""
        level = self.level()
        self.capacity = float(per_minute)
        self._rate = per_minute / 60.0
        self._level = min(level, self.capacity)


class DailyAllowance:
    """``per_day`` units a UTC day, ``used`` of them used already; the count starts again at
    00:00 UTC. A charge may use more than the allowance (a debt for the rest of the day)."""

    def __init__(self, per_day: int, used: int = 0, *,
                 wall: Callable[[], float] = time.time) -> None:
        self.per_day = per_day
        self._wall = wall
        self._day = self._today()
        self.used = used

    def _today(self) -> str:
        return datetime.datetime.fromtimestamp(self._wall(), datetime.timezone.utc).strftime(
            "%Y-%m-%d")

    def _roll(self) -> None:
        today = self._today()
        if today != self._day:
            self._day, self.used = today, 0

    @property
    def day(self) -> str:
        """The UTC day it counts, ``YYYY-MM-DD``."""
        self._roll()
        return self._day

    @property
    def left(self) -> int:
        """What is left today (below 0: used beyond it)."""
        self._roll()
        return self.per_day - self.used

    def take(self, want: int) -> int:
        """Up to ``want``, never more than is left today: what was taken."""
        taken = max(0, min(want, self.left))
        self.used += taken
        return taken

    def charge(self, amount: int) -> None:
        self._roll()
        self.used += amount

    def give_back(self, amount: int) -> None:
        self._roll()
        self.used = max(0, self.used - amount)

    def seconds_until_reset(self) -> float:
        """Seconds until 00:00 UTC, when the count starts again."""
        return _DAY_SECONDS - (self._wall() % _DAY_SECONDS)
