"""Running a plan: the warmup, then ``concurrency`` clients in a closed loop.

Holds: ``BenchResult`` (every measured timing, and the run's own start and end) and
``BenchRunner``.

Each client is a daemon thread that takes the next ticket and sends its request, until the
count is reached or the deadline has passed (requests in flight then finish and count). The main
thread waits in short steps, so Ctrl+C reaches it: the run stops at once, ``interrupted``, with
what was measured so far. Under an injected clock and one client the run is deterministic.
"""

from __future__ import annotations

import dataclasses
import threading
import time
import uuid
from typing import TYPE_CHECKING, Callable, Optional

from omnia_infer.inference.bench.timing import RequestTiming, TimedRequest
from omnia_infer.inference.bench.workload import Workload

if TYPE_CHECKING:
    from omnia_infer.inference.bench.endpoint import ChatEndpoint
    from omnia_infer.inference.bench.plan import BenchPlan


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

    #: How long the main thread waits on a client between looks for Ctrl+C.
    JOIN_STEP_S = 0.2

    def __init__(self, plan: "BenchPlan", endpoint: "ChatEndpoint", *,
                 clock: Callable[[], float] = time.perf_counter,
                 on_timing: Callable[[RequestTiming], None] = lambda timing: None,
                 run_id: Optional[str] = None) -> None:
        self._plan = plan
        self._workload = Workload(plan)
        self._timed = TimedRequest(endpoint, clock)
        self._clock = clock
        self._on_timing = on_timing
        self.run_id = run_id or uuid.uuid4().hex[:8]
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._issued = 0
        self._deadline: Optional[float] = None
        self._timings: list[tuple[int, RequestTiming]] = []

    def run(self) -> BenchResult:
        started: Optional[float] = None
        interrupted = False
        try:
            for n in range(1, self._plan.warmup + 1):  # a cold model loads here: Ctrl+C too
                self._timed.run(f"bench-{self.run_id}-w{n}", self._workload.body(-n))
            started = self._clock()
            if self._plan.duration_s is not None:
                self._deadline = started + self._plan.duration_s
            clients = [threading.Thread(target=self._client, daemon=True,
                                        name=f"bench-client-{n}")
                       for n in range(self._plan.concurrency)]
            for client in clients:
                client.start()
            for client in clients:
                while client.is_alive():
                    client.join(self.JOIN_STEP_S)
        except KeyboardInterrupt:
            self._stop.set()
            interrupted = True
        ended = self._clock()
        if started is None:
            started = ended
        with self._lock:
            timings = tuple(timing for _n, timing in sorted(self._timings,
                                                            key=lambda pair: pair[0]))
        return BenchResult(timings, started, ended, interrupted)

    def _ticket(self) -> Optional[int]:
        """The next request's number; None once the run is over."""
        with self._lock:
            if self._stop.is_set():
                return None
            if self._plan.requests is not None and self._issued >= self._plan.requests:
                return None
            if self._deadline is not None and self._clock() >= self._deadline:
                return None
            self._issued += 1
            return self._issued

    def _client(self) -> None:
        while (n := self._ticket()) is not None:
            timing = self._timed.run(f"bench-{self.run_id}-{n}", self._workload.body(n))
            with self._lock:
                self._timings.append((n, timing))
            self._on_timing(timing)
