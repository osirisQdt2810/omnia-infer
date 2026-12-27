"""The operator's views of the running server.

Holds: ``ControlRouter`` (``GET /admin/status``, ``POST /admin/warm``, ``/admin/stop``,
``GET /admin/routes``: admin scope, not in the client, an operator's view of the route table,
and ``POST /admin/gateway/recycle``: admin scope, not in the client, the gateway workers
replaced one at a time)
and ``NodesRouter`` (``GET /admin/nodes``, admin scope: a cluster's other machines; not in the
client, its shape free to grow)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from fastapi import APIRouter, Request

from omnia_infer.client.schemas.admin.status import ServerStatus, StopRequest, WarmRequest

if TYPE_CHECKING:
    from omnia_infer.coordinator.admin.control.service import ControlService
    from omnia_infer.coordinator.admin.nodes.service import NodeService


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
        router.add_api_route("/admin/gateway/recycle", self.recycle, methods=["POST"],
                             status_code=202, response_model=dict,
                             responses={202: {"description": "Begun", "content": {
                                 "application/json": {"schema": {
                                     "type": "object", "required": ["recycling"],
                                     "properties": {"recycling": {"type": "integer"}}}}}}},
                             summary="Replace the gateway workers (Windows: all at once) (admin)")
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

    async def recycle(self) -> dict:
        """Begin replacing every gateway worker. Linux and macOS: one at a time, each
        replacement started and ready before the worker it replaces is told to drain, so no
        request fails. Windows: all at once on a newly opened port (only one worker accepts
        there): the requests being answered finish, connections waiting are reset, and if the
        new workers fail to start they are retried with backoff. ``409 busy`` while one runs or
        the server stops; ``501 not_configured`` with one process."""
        return {"recycling": self.control.recycle()}


class NodesRouter:
    def __init__(self, nodes: "NodeService") -> None:
        self.nodes = nodes

    def router(self) -> APIRouter:
        router = APIRouter()
        router.add_api_route("/admin/nodes", self.list_nodes, methods=["GET"],
                             response_model=list[dict],
                             summary="The cluster's other machines (admin)")
        return router

    async def list_nodes(self) -> list[dict]:
        """Each node: its state, why it was lost, its epoch, version, platform and proxy, how
        long since it reported, its devices and replicas, and what it holds installed."""
        return self.nodes.nodes()
