"""Long work with progress and cancel: one ``Job`` per prepare/fetch/selection/remove/migrate.

    job.py                Job: id, kind, target, state, MonotonicProgress, CancelToken
    job_board.py          JobBoard: FIFO, one running, <= 8 queued, last 20 kept
    job_runner.py         JobRunner: runs a Job's steps as one asyncio task
    monotonic_progress.py MonotonicProgress (0.4.2's rule: percent never goes back)
    steps/                one JobStep subclass per kind of work
"""

from omnia_infer.services.jobs.job import CancelToken, Job
from omnia_infer.services.jobs.job_board import JobBoard
from omnia_infer.services.jobs.job_runner import JobRunner
from omnia_infer.services.jobs.monotonic_progress import MonotonicProgress

__all__ = ["CancelToken", "Job", "JobBoard", "JobRunner", "MonotonicProgress"]
