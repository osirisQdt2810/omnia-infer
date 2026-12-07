"""``ConfigSwap``: 0.5's ``Gateway.reconfigure`` — drain in-flight requests, then swap.

Every request runs inside :meth:`using`, which counts it; :meth:`swap` waits (up to
``drain_timeout_seconds``) for the requests in flight to finish, holding new ones back, then
calls the swap itself. A streamed reply is counted until its headers are sent, so a swap may cut
a long stream short.

Holds: ``DrainTimeout``, ``ConfigSwap``.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from typing import AsyncIterator, Awaitable, Callable, ClassVar

from omnia_infer.inference.serving.scheduling.placement import EngineBusy


class DrainTimeout(EngineBusy):
    """Requests were still in flight when the drain ran out; nothing was swapped."""


class ConfigSwap:
    drain_timeout_seconds: ClassVar[float] = 300.0
    poll_seconds: ClassVar[float] = 0.05

    def __init__(self) -> None:
        self._in_flight = 0
        self._swapping = False
        self._lock = asyncio.Lock()

    @property
    def in_flight(self) -> int:
        return self._in_flight

    @property
    def swapping(self) -> bool:
        """Whether :meth:`swap` is inside ``apply`` right now — the only window
        ``InferenceService`` answers ``model_not_ready`` for a model that IS registered (a
        selection/prepare job merely running or queued, with the old model still served, is
        not this)."""
        return self._swapping

    @contextlib.asynccontextmanager
    async def using(self) -> AsyncIterator[None]:
        """One request: counted, so a swap waits for it, and held back while a swap runs."""
        while self._swapping:
            await asyncio.sleep(self.poll_seconds)
        self._in_flight += 1
        try:
            yield
        finally:
            self._in_flight -= 1

    async def swap(self, apply: Callable[[], Awaitable[None]]) -> None:
        """Wait for the requests in flight, then run ``apply`` (the actual swap).

        Raises:
            DrainTimeout: requests were still in flight after the drain timeout; nothing changed.
        """
        async with self._lock:
            self._swapping = True
            try:
                deadline = time.monotonic() + self.drain_timeout_seconds
                while self._in_flight:
                    if time.monotonic() >= deadline:
                        raise DrainTimeout(f"{self._in_flight} request(s) still in flight after "
                                          f"{self.drain_timeout_seconds:.0f}s; nothing was "
                                          "changed")
                    await asyncio.sleep(self.poll_seconds)
                await apply()
            finally:
                self._swapping = False
