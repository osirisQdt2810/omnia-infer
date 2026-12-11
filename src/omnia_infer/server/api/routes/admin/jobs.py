"""``JobsRouter``: ``GET /admin/jobs``, ``/admin/jobs/{id}``, ``DELETE`` to cancel."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import APIRouter

from omnia_infer.client.schemas.admin.jobs import Job
from omnia_infer.core.errors import NotFound
from omnia_infer.server.api.dependencies import ApiDependencies
from omnia_infer.server.services.tenancy.tokens import Permission

if TYPE_CHECKING:
    from omnia_infer.server.services.jobs import JobBoard


class JobsRouter:
    def __init__(self, job_board: "JobBoard") -> None:
        self.job_board = job_board

    def router(self) -> APIRouter:
        router = APIRouter()
        router.add_api_route("/admin/jobs", self.list_jobs, methods=["GET"],
                             response_model=list[Job])
        router.add_api_route("/admin/jobs/{job_id}", self.one_job, methods=["GET"],
                             response_model=Job)
        router.add_api_route("/admin/jobs/{job_id}", self.cancel, methods=["DELETE"],
                             response_model=Job,
                             dependencies=[ApiDependencies.require(Permission.MODELS_MANAGE)])
        return router

    async def list_jobs(self) -> list[Job]:
        return [job.to_schema() for job in self.job_board.list()]

    async def one_job(self, job_id: str) -> Job:
        job = self.job_board.get(job_id)
        if job is None:
            raise NotFound(f"no job {job_id!r}")
        return job.to_schema()

    async def cancel(self, job_id: str) -> Job:
        job = self.job_board.cancel(job_id)
        if job is None:
            raise NotFound(f"no job {job_id!r}")
        return job.to_schema()
