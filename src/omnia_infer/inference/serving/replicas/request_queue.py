"""``RequestQueue``: per worker, concurrency slots plus a bounded waiting room.

``[queue] depth = 16, timeout_seconds = 120``: a request past the slots waits in a FIFO room no
deeper than ``depth``; past that, or past ``timeout_seconds`` in it, the answer is
``503 queue_full`` with ``Retry-After`` — never an unbounded wait.

Holds: ``QueueFull``, ``RequestQueue``.
"""

from __future__ import annotations

import asyncio
import contextlib
from typing import AsyncIterator


class QueueFull(RuntimeError):
    """The waiting room is full, or the wait timed out. Try again shortly."""


class RequestQueue:
    def __init__(self, max_concurrency: int = 1, depth: int = 16,
                timeout_seconds: float = 120.0) -> None:
        self.max_concurrency = max_concurrency
        self.depth = depth
        self.timeout_seconds = timeout_seconds
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._waiting = 0
        self._in_flight = 0
        self._count_lock = asyncio.Lock()

    @property
    def in_flight(self) -> int:
        return self._in_flight

    @property
    def waiting(self) -> int:
        return self._waiting

    @contextlib.asynccontextmanager
    async def admit(self) -> AsyncIterator[None]:
        """One request's slot: counted in flight for its life. FIFO over the semaphore (asyncio's
        own ``Semaphore`` already wakes waiters in the order they asked)."""
        async with self._count_lock:
            if self._waiting >= self.depth:
                raise QueueFull("the queue is full; try again shortly")
            self._waiting += 1
        try:
            try:
                await asyncio.wait_for(self._semaphore.acquire(), timeout=self.timeout_seconds)
            except asyncio.TimeoutError:
                raise QueueFull("timed out waiting for a free slot") from None
        finally:
            async with self._count_lock:
                self._waiting -= 1
        self._in_flight += 1
        try:
            yield
        finally:
            self._in_flight -= 1
            self._semaphore.release()
