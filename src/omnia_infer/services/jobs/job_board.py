"""``JobBoard``: FIFO, one running AT A TIME, at most 8 queued, the last 20 finished kept.

One job runs at once (a single consumer task), not one task per submission: two ``prepare``s of
the same engine racing to build the same venv, or a ``selection`` applying against a
``ModelManager`` another ``selection`` is mid-swap on, are not "jobs are admin-only and rare"
(§4) — they are a new design hazard a FIFO already rules out. Jobs are still cheap to queue
(submission never blocks), only their WORK is now one-at-a-time.
"""

from __future__ import annotations

import asyncio
from typing import Optional, Sequence

from omnia_infer.services.failures import Busy
from omnia_infer.services.jobs.job import Job
from omnia_infer.services.jobs.job_runner import JobRunner
from omnia_infer.services.jobs.steps.job_step import JobStep


class JobBoard:
    max_queued = 8
    keep_done = 20

    def __init__(self, runner: Optional[JobRunner] = None) -> None:
        self._runner = runner or JobRunner()
        self._jobs: dict[str, Job] = {}
        self._live: list[str] = []  # queued + running, FIFO
        self._done: list[str] = []  # finished, oldest first
        self._queue: "asyncio.Queue[tuple[Job, Sequence[JobStep]]]" = asyncio.Queue()
        self._consumer: Optional[asyncio.Task] = None

    def submit(self, kind: str, target: str, steps: Sequence[JobStep], *,
              affected_kinds: Optional[frozenset] = None) -> Job:
        """Raises :class:`~omnia_infer.services.failures.Busy` when the queue is already full."""
        if len(self._live) >= 1 + self.max_queued:
            raise Busy("the job queue is full; try again shortly")
        job = Job(kind=kind, target=target, affected_kinds=affected_kinds)
        self._jobs[job.id] = job
        self._live.append(job.id)
        if self._consumer is None or self._consumer.done():
            self._consumer = asyncio.ensure_future(self._consume())
        self._queue.put_nowait((job, steps))
        return job

    async def _consume(self) -> None:
        """The one worker of every job this board is ever given, in submission order."""
        while True:
            job, steps = await self._queue.get()
            await self._run(job, steps)

    async def _run(self, job: Job, steps: Sequence[JobStep]) -> None:
        try:
            await self._runner.run(job, steps)
        finally:
            if job.id in self._live:
                self._live.remove(job.id)
            self._done.append(job.id)
            while len(self._done) > self.keep_done:
                stale = self._done.pop(0)
                self._jobs.pop(stale, None)

    def get(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    def list(self) -> list[Job]:
        return [self._jobs[i] for i in (*self._live, *reversed(self._done)) if i in self._jobs]

    def cancel(self, job_id: str) -> Optional[Job]:
        job = self._jobs.get(job_id)
        if job is not None:
            job.cancel.cancel()
        return job
