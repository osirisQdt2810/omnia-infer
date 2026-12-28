"""Long work with progress and cancel: the job board and what it runs.

    STATES              a job's states: queued | running | done | failed | cancelled
    Job                 one prepare/fetch/remove: id, kind, target, state, progress, freed_mib
    JobRunner           runs a Job's steps as one asyncio task
    JobBoard            FIFO, one running, <= 8 queued, last 20 kept
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import uuid
from typing import Optional, Sequence

from omnia_infer.coordinator.admin.jobs.base import CancelToken, JobStep, MonotonicProgress
from omnia_infer.core.errors import Busy, InferFailure
from omnia_infer.core.file_names import FileNames

_LOG = logging.getLogger(__name__)
_FILES = FileNames()
#: A job's life, in order (never backwards once ``running``).
STATES = ("queued", "running", "done", "failed", "cancelled")


@dataclasses.dataclass
class Job:
    kind: str  # "prepare" | "fetch" | "remove"
    target: str  # a model id
    id: str = dataclasses.field(default_factory=lambda: uuid.uuid4().hex)
    state: str = "queued"
    message: str = ""
    error_code: Optional[str] = None
    progress: MonotonicProgress = dataclasses.field(default_factory=MonotonicProgress)
    cancel: CancelToken = dataclasses.field(default_factory=CancelToken)
    #: Disk space its steps freed (a remove's weights), summed as each step ends.
    freed_mib: int = 0

    @property
    def percent(self) -> float:
        return self.progress.value

    def to_schema(self):
        """This job as the wire shape (``omnia_infer.client.schemas.admin.jobs.Job``): what its
        ``message`` says of a file (pip's words, an ``OSError``'s) without the folders."""
        from omnia_infer.client.schemas.admin.jobs import Job as JobSchema

        return JobSchema(id=self.id, kind=self.kind, target=self.target, state=self.state,
                         percent=self.percent, message=_FILES.without_folders(self.message),
                         error_code=self.error_code, freed_mib=self.freed_mib)


class JobRunner:
    async def run(self, job: "Job", steps: Sequence["JobStep"]) -> None:
        job.state = "running"
        try:
            for step in steps:
                if job.cancel.cancelled:
                    job.state = "cancelled"
                    return
                await step.run(job.progress, job.cancel)
                job.freed_mib += getattr(step, "freed_mib", 0)
            if job.cancel.cancelled:
                job.state = "cancelled"
                return
            job.progress.set(100.0)
            job.state = "done"
        except Exception as exc:  # noqa: BLE001 - a job's failure is reported, never raised
            if job.cancel.cancelled:
                # The step stopped because it was asked to (an env build or a download
                # cancelled partway, its half-built env already removed): a cancel, not a
                # failure, and no error code.
                job.state = "cancelled"
                return
            job.state = "failed"
            if isinstance(exc, InferFailure):
                job.message, job.error_code = exc.message, exc.code
            else:
                job.message, job.error_code = str(exc) or type(exc).__name__, "engine_error"
            _LOG.warning("%s %s failed: %s", job.kind, job.target, job.message)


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

    def submit(self, kind: str, target: str, steps: Sequence[JobStep]) -> Job:
        """Raises :class:`~omnia_infer.core.errors.Busy` when the queue is already full."""
        if len(self._live) >= 1 + self.max_queued:
            raise Busy("the job queue is full; try again shortly")
        job = Job(kind=kind, target=target)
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
