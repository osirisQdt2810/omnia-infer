"""``IdleReaper``: stops a replica once its own kind of device (``cpu``/``gpu``) has been idle
past the timeout in force (0.5's ``/admin/settings`` semantics)."""

from __future__ import annotations

import asyncio
import contextlib
from typing import TYPE_CHECKING, Callable, Optional

if TYPE_CHECKING:
    from omnia_infer.inference.serving.replicas.pool import WorkerPool


class IdleReaper:
    def __init__(self, pools: Callable[[], list[tuple["WorkerPool", bool]]],
                idle_timeout_seconds_on: Callable[[str], float],
                interval_seconds: float = 20.0) -> None:
        """``pools()`` lists every ``(WorkerPool, on_gpu)`` live right now;
        ``idle_timeout_seconds_on("cpu"|"gpu")`` reads the timeout in force for that kind of
        device."""
        self._pools = pools
        self._idle_timeout_seconds_on = idle_timeout_seconds_on
        self.interval_seconds = interval_seconds
        self._task: Optional[asyncio.Task] = None

    def start(self) -> None:
        self._task = asyncio.create_task(self._loop())

    async def _loop(self) -> None:
        while True:
            await asyncio.sleep(self.interval_seconds)
            for pool, on_gpu in self._pools():
                await pool.stop_if_idle(self._idle_timeout_seconds_on("gpu" if on_gpu else "cpu"))

    async def stop(self) -> None:
        if self._task is None:
            return
        self._task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._task
        self._task = None
