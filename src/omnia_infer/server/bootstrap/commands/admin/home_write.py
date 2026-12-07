"""An admin CLI write on a home: held under the gateway's own lock, and waited to its end.

    WriteLock   the SAME ``HomeLock`` ``serve`` takes, held for one CLI write — a CLI write
                refuses, instead of racing a live gateway's own install/selection state (or
                another CLI write on the same home), the moment one already holds it
    JobWait     runs a long-lived service call (prepare, fetch, remove, a selection) to its
                end, printing progress — a server-side CLI has no card to poll
                ``GET /admin/jobs/{id}`` for it
"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from typing import TYPE_CHECKING, Iterator

from omnia_infer.core.home import HomeLock

if TYPE_CHECKING:
    from pathlib import Path

    from omnia_infer.server.services.jobs import Job, JobBoard


class WriteLock:
    """One home's own gateway lock (``state/gateway.lock``), held only for the span of one CLI
    write; released the moment it ends, successfully or not."""

    #: Not a real server: distinguishes a CLI write's own, momentary hold from an actual
    #: ``serve``'s in the lock file's own ``port`` field.
    _NOT_SERVING = 0

    def __init__(self, lock_file: "Path") -> None:
        self._lock = HomeLock(lock_file)

    @contextmanager
    def held(self) -> Iterator[None]:
        """Raises :class:`~omnia_infer.core.home.HomeInUse` when a live gateway, or another CLI
        write, already holds this home."""
        self._lock.acquire(self._NOT_SERVING)
        try:
            yield
        finally:
            self._lock.release()


#: How often to check on a running job.
POLL_SECONDS = 0.2


class JobWait:
    def __init__(self, job_board: "JobBoard") -> None:
        self.job_board = job_board

    async def run(self, job: "Job") -> "Job":
        """``job`` once it is ``done``/``failed``/``cancelled``, printing its percent as it
        changes."""
        last_percent = -1
        while True:
            current = self.job_board.get(job.id) or job
            if current.percent != last_percent:
                print(f"\r{current.kind} {current.target or ''}: {round(current.percent)}%",
                     end="", flush=True)
                last_percent = current.percent
            if current.state in ("done", "failed", "cancelled"):
                print()
                return current
            await asyncio.sleep(POLL_SECONDS)
