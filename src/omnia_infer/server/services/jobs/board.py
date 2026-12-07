"""Long work with progress and cancel: the job board and what it runs.

    STATES              a job's states: queued | running | done | failed | cancelled
    MonotonicProgress   a percent that never goes back (0.4.2's rule)
    CancelToken, Job    one prepare/fetch/selection/remove: id, kind, target, state, progress
    JobStep             the ABC every step implements: run(progress, cancel)
    JobRunner           runs a Job's steps as one asyncio task
    JobBoard            FIFO, one running, <= 8 queued, last 20 kept
"""

from __future__ import annotations

import abc
import asyncio
import dataclasses
import uuid
from typing import Optional, Sequence

from omnia_infer.core.errors import Busy, InferFailure


class MonotonicProgress:
    def __init__(self) -> None:
        self._value = 0.0

    @property
    def value(self) -> float:
        return self._value

    def set(self, value: float) -> None:
        self._value = max(self._value, min(100.0, value))

    def weighted(self, done: int, total: int, *, base: float, span: float) -> None:
        """``base + span * (done / total)`` — one step's share of a job's whole bar."""
        if total <= 0:
            self.set(base + span)
            return
        self.set(base + span * (done / total))


#: A job's life, in order (never backwards once ``running``).
STATES = ("queued", "running", "done", "failed", "cancelled")


class CancelToken:
    def __init__(self) -> None:
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    @property
    def cancelled(self) -> bool:
        return self._cancelled


@dataclasses.dataclass
class Job:
    kind: str  # "prepare" | "fetch" | "selection" | "remove"
    target: str  # a model id, or "" (selection)
    id: str = dataclasses.field(default_factory=lambda: uuid.uuid4().hex)
    state: str = "queued"
    message: str = ""
    error_code: Optional[str] = None
    progress: MonotonicProgress = dataclasses.field(default_factory=MonotonicProgress)
    cancel: CancelToken = dataclasses.field(default_factory=CancelToken)
    #: Which kinds this job may leave not-ready (``InferenceService``'s own check, so an
    #: unrelated kind keeps answering while this one is mid-pick); None means "every kind"
    #: (any job this is never set for).
    affected_kinds: Optional[frozenset] = None

    @property
    def percent(self) -> float:
        return self.progress.value

    def to_schema(self):
        """This job as the wire shape (``omnia_infer.client.schemas.admin.jobs.Job``)."""
        from omnia_infer.client.schemas.admin.jobs import Job as JobSchema

        return JobSchema(id=self.id, kind=self.kind, target=self.target, state=self.state,
                         percent=self.percent, message=self.message, error_code=self.error_code)


class JobStep(abc.ABC):
    @abc.abstractmethod
    async def run(self, progress: "MonotonicProgress", cancel: "CancelToken") -> None: ...


class JobRunner:
    async def run(self, job: "Job", steps: Sequence["JobStep"]) -> None:
        job.state = "running"
        try:
            for step in steps:
                if job.cancel.cancelled:
                    job.state = "cancelled"
                    return
                await step.run(job.progress, job.cancel)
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
            elif isinstance(exc, InferFailure):
                job.state = "failed"
                job.message = exc.message
                job.error_code = exc.code
            else:
                job.state = "failed"
                job.message = str(exc) or type(exc).__name__
                job.error_code = "engine_error"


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
        """Raises :class:`~omnia_infer.core.errors.Busy` when the queue is already full."""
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
