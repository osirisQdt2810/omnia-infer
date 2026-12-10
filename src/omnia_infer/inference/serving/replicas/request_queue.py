"""``RequestQueue``: per worker, concurrency slots plus a bounded waiting room.

``[queue] depth = 16, timeout_seconds = 120``: a request past the slots waits in a FIFO room no
deeper than ``depth``; past that, or past ``timeout_seconds`` in it, the answer is
``503 queue_full`` with ``Retry-After`` — never an unbounded wait. A request waiting for its
replica to load (:meth:`RequestQueue.wait_for_start`) takes a place in the same room, for at most
``[queue] load_wait_seconds``; past that it is ``503 model_not_ready`` (:class:`LoadTimeout`),
while the load itself goes on.

Holds: ``QueueFull``, ``LoadTimeout``, ``RequestQueue``.
"""

from __future__ import annotations

import asyncio
import contextlib
from typing import AsyncIterator, Awaitable


class QueueFull(RuntimeError):
    """The waiting room is full, or the wait timed out. Try again shortly."""


class LoadTimeout(RuntimeError):
    """The model did not finish loading (or find room to load) within the wait allowed; it may
    still be loading. Try again shortly."""


class RequestQueue:
    def __init__(self, max_concurrency: int = 1, depth: int = 16,
                timeout_seconds: float = 120.0) -> None:
        self.max_concurrency = max_concurrency
        self.depth = depth
        self.timeout_seconds = timeout_seconds
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._waiting = 0
        self._awaiting_start = 0
        self._held = 0
        self._in_flight = 0
        self._count_lock = asyncio.Lock()

    @property
    def in_flight(self) -> int:
        return self._in_flight

    @property
    def waiting(self) -> int:
        """Requests waiting for a slot on a running replica (not those waiting for it to
        load): they will run on it, so a replica with any is not idle."""
        return self._waiting

    @property
    def awaiting_start(self) -> int:
        """Requests waiting for this replica's start, to run on it the moment it is up."""
        return self._awaiting_start

    @property
    def held(self) -> int:
        """Requests held at its pool's door while the pool drains."""
        return self._held

    @property
    def full(self) -> bool:
        """Whether its waiting room is full: a request that must wait here now is refused
        (``QueueFull``)."""
        return self._waiting + self._awaiting_start + self._held >= self.depth

    async def _enter(self) -> None:
        async with self._count_lock:
            if self.full:
                raise QueueFull("the queue is full; try again shortly")

    @contextlib.asynccontextmanager
    async def admit(self) -> AsyncIterator[None]:
        """One request's slot: counted in flight for its life. FIFO over the semaphore (asyncio's
        own ``Semaphore`` already wakes waiters in the order they asked)."""
        await self._enter()
        self._waiting += 1
        try:
            try:
                await asyncio.wait_for(self._semaphore.acquire(), timeout=self.timeout_seconds)
            except asyncio.TimeoutError:
                raise QueueFull("timed out waiting for a free slot") from None
        finally:
            self._waiting -= 1
        self._in_flight += 1
        try:
            yield
        finally:
            self._in_flight -= 1
            self._semaphore.release()

    async def wait_for_start(self, started: Awaitable[object], timeout: float, *,
                             held: bool = False) -> None:
        """Wait for ``started`` within ``timeout`` seconds, holding a place in the waiting room
        meanwhile: the replica's own start (counted in :attr:`awaiting_start`: the request is
        to run on it), or with ``held`` its pool's door reopening (counted for the depth only:
        it waits for the replica to go, not to stay).

        Raises:
            QueueFull: the waiting room is already full.
            LoadTimeout: ``started`` did not finish within ``timeout``.
        """
        await self._enter()
        step = (0, 1) if held else (1, 0)
        self._awaiting_start, self._held = self._awaiting_start + step[0], self._held + step[1]
        try:
            await asyncio.wait_for(started, timeout=max(timeout, 0.0))
        except asyncio.TimeoutError:
            raise LoadTimeout(f"not loaded within {timeout:.0f}s; it may still be loading, "
                              "try again shortly") from None
        finally:
            self._awaiting_start, self._held = (self._awaiting_start - step[0],
                                                self._held - step[1])
