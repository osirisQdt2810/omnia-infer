"""``JobBoard``: FIFO, one running, at most 8 queued, the last 20 finished kept.

Jobs are admin-only and rare (§4): one board, process-wide, is enough — no shared queue is
needed even with several gateways (each home's jobs are its own).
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

    def submit(self, kind: str, target: str, steps: Sequence[JobStep]) -> Job:
        """Raises :class:`~omnia_infer.services.failures.Busy` when the queue is already full."""
        if len(self._live) >= 1 + self.max_queued:
            raise Busy("the job queue is full; try again shortly")
        job = Job(kind=kind, target=target)
        self._jobs[job.id] = job
        self._live.append(job.id)
        asyncio.ensure_future(self._run(job, steps))
        return job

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
