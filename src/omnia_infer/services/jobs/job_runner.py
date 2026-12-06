"""``JobRunner``: runs a job's steps, in order, as one asyncio task."""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

from omnia_infer.services.failures import InferFailure

if TYPE_CHECKING:
    from omnia_infer.services.jobs.job import Job
    from omnia_infer.services.jobs.steps.job_step import JobStep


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
        except InferFailure as exc:
            job.state = "failed"
            job.message = exc.message
            job.error_code = exc.code
        except Exception as exc:  # noqa: BLE001 - a job's failure is reported, never raised
            job.state = "failed"
            job.message = str(exc) or type(exc).__name__
            job.error_code = "engine_error"
