"""Running a plan: the warmup, then ``concurrency`` clients in a closed loop.

Holds: ``BenchResult`` (every measured timing, and the run's own start and end) and
``BenchRunner``.

One event loop and no threads (architecture §6.13: a load generator is a hot path too): each
client is a task that takes the next ticket and sends its request, until the count is reached
or the deadline has passed (requests in flight then finish and count). The loop wakes in short
steps, so Ctrl+C reaches it even while every client waits on a reply: the run stops at once,
``interrupted``, with what was measured so far. Under an injected clock and one client the run
is deterministic.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import time
import uuid
from typing import TYPE_CHECKING, Callable, Optional

from omnia_infer.bootstrap.commands.tools.bench.load.timing import RequestTiming, TimedRequest
from omnia_infer.bootstrap.commands.tools.bench.load.workload import Workload

if TYPE_CHECKING:
    from omnia_infer.bootstrap.commands.tools.bench.load.endpoint import ChatEndpoint
    from omnia_infer.bootstrap.commands.tools.bench.plan import BenchPlan


@dataclasses.dataclass(frozen=True)
class BenchResult:
    #: In the order they were sent; the warmup is not among them.
    timings: tuple[RequestTiming, ...]
    started: float
    ended: float
    interrupted: bool


class BenchRunner:
    """Sends a plan's requests through an endpoint; each request's id is
    ``bench-<run id>-<n>`` (``-w<n>`` for the warmup), so the gateway's access lines join."""

    #: How often the loop wakes, so Ctrl+C is seen while every client waits.
    JOIN_STEP_S = 0.2

    def __init__(self, plan: "BenchPlan", endpoint: "ChatEndpoint", *,
                 clock: Callable[[], float] = time.perf_counter,
                 on_timing: Callable[[RequestTiming], None] = lambda timing: None,
                 run_id: Optional[str] = None) -> None:
        self._plan = plan
        self._workload = Workload(plan)
        self._timed = TimedRequest(endpoint, clock)
        self._endpoint = endpoint
        self._clock = clock
        self._on_timing = on_timing
        self.run_id = run_id or uuid.uuid4().hex[:8]
        self._issued = 0
        self._deadline: Optional[float] = None
        self._started: Optional[float] = None
        self._timings: list[tuple[int, RequestTiming]] = []

    def run(self) -> BenchResult:
        """The whole run, on a loop of its own; Ctrl+C ends it with what was measured."""
        loop = asyncio.new_event_loop()
        main = loop.create_task(self._run())
        interrupted = False
        try:
            loop.run_until_complete(main)
        except KeyboardInterrupt:
            interrupted = True
            main.cancel()
            with contextlib.suppress(BaseException):
                loop.run_until_complete(main)
        finally:
            close = getattr(self._endpoint, "close", None)
            if close is not None:
                close()
            with contextlib.suppress(BaseException):
                loop.run_until_complete(loop.shutdown_asyncgens())  # a reply's lines, unread
            loop.close()
        ended = self._clock()
        started = self._started if self._started is not None else ended
        timings = tuple(timing for _n, timing in sorted(self._timings, key=lambda pair: pair[0]))
        return BenchResult(timings, started, ended, interrupted)

    async def _run(self) -> None:
        ticker = asyncio.ensure_future(self._tick())
        try:
            for n in range(1, self._plan.warmup + 1):  # a cold model loads here: Ctrl+C too
                await self._timed.run(f"bench-{self.run_id}-w{n}", self._workload.body(-n))
            self._started = self._clock()
            if self._plan.duration_s is not None:
                self._deadline = self._started + self._plan.duration_s
            await asyncio.gather(*(self._client() for _ in range(self._plan.concurrency)))
        finally:
            ticker.cancel()

    async def _tick(self) -> None:
        """Wake the loop every :attr:`JOIN_STEP_S`, so an interrupt is handled promptly."""
        while True:
            await asyncio.sleep(self.JOIN_STEP_S)

    def _ticket(self) -> Optional[int]:
        """The next request's number; None once the run is over."""
        if self._plan.requests is not None and self._issued >= self._plan.requests:
            return None
        if self._deadline is not None and self._clock() >= self._deadline:
            return None
        self._issued += 1
        return self._issued

    async def _client(self) -> None:
        while (n := self._ticket()) is not None:
            timing = await self._timed.run(f"bench-{self.run_id}-{n}", self._workload.body(n))
            self._timings.append((n, timing))
            self._on_timing(timing)
