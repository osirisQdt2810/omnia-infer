"""``/setup``: choosing a managed home's mode and models (an admin token), and its job."""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from omnia_infer.server.access import AccessGuard
from omnia_infer.server.error_response import ErrorResponse
from omnia_infer.server.routes.json_body import JsonBody
from omnia_infer.server.setup import SetupRefused, SetupService


class SetupRoutes:
    """The setup API over HTTP; :class:`SetupService` does the work."""

    def __init__(self, setup: SetupService) -> None:
        self.setup = setup

    def router(self) -> APIRouter:
        router = APIRouter()
        router.add_api_route("/setup", self.get_setup, methods=["GET"])
        router.add_api_route("/setup", self.put_setup, methods=["PUT"])
        router.add_api_route("/setup/job", self.cancel_setup, methods=["DELETE"])
        return router

    async def get_setup(self) -> JSONResponse:
        """What is served, and the last setup job: a client polls this while one runs."""
        return JSONResponse(self.setup.status())

    async def put_setup(self, request: Request) -> JSONResponse:
        """Choose the mode and models (an admin token): 202 and the job, or the refusal."""
        refused = AccessGuard.forbidden(request)
        if refused is not None:
            return refused
        try:
            return JSONResponse(await self.setup.request(
                await JsonBody.read(request, default=None)), status_code=202)
        except SetupRefused as exc:
            return ErrorResponse(exc.status, str(exc), exc.code)

    async def cancel_setup(self, request: Request) -> JSONResponse:
        """Cancel the running setup's download (an admin token); the config stays as it was."""
        refused = AccessGuard.forbidden(request)
        if refused is not None:
            return refused
        try:
            return JSONResponse(self.setup.cancel())
        except SetupRefused as exc:
            return ErrorResponse(exc.status, str(exc), exc.code)
