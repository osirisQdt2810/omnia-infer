"""``ControlRouter``: ``GET /admin/status``, ``POST /admin/warm``, ``/admin/stop``, and
``GET /admin/routes`` (admin scope; not in the client: an operator's view of the route table)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from fastapi import APIRouter, Request

from omnia_infer.client.schemas.admin.status import ServerStatus, StopRequest, WarmRequest

if TYPE_CHECKING:
    from omnia_infer.server.services.admin import ControlService


class ControlRouter:
    def __init__(self, control: "ControlService") -> None:
        self.control = control

    def router(self) -> APIRouter:
        router = APIRouter()
        router.add_api_route("/admin/status", self.status, methods=["GET"],
                             response_model=ServerStatus)
        router.add_api_route("/admin/warm", self.warm, methods=["POST"], status_code=202)
        router.add_api_route("/admin/stop", self.stop, methods=["POST"])
        router.add_api_route("/admin/routes", self.routes, methods=["GET"],
                             response_model=dict, summary="The route table (admin)")
        return router

    async def status(self, request: Request) -> ServerStatus:
        """Every model and mode: where each replica runs, its load and its offload. A replica's
        ``argv`` (what it was started with, secrets masked) is shown to an admin token only;
        any other token gets it empty."""
        return self.control.status(admin=request.state.holder.admin)

    async def warm(self, body: Optional[WarmRequest] = None) -> dict:
        body = body or WarmRequest()
        warming = await self.control.warm(body.models or [])
        return {"warming": warming}

    async def stop(self, body: Optional[StopRequest] = None) -> dict:
        body = body or StopRequest()
        stopped = await self.control.stop(body.device)
        return {"stopped": True, "device": body.device or "all", "models": stopped}

    async def routes(self) -> dict:
        """The route table now: every model and mode, its replicas in order (their state, node,
        device and engine gauges), its routing profile and admission limits."""
        return self.control.routes()
