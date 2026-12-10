"""``NodesRouter``: ``GET /admin/nodes`` (admin scope): a cluster's other machines. Not in the
client: an operator's view, its shape free to grow."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import APIRouter

if TYPE_CHECKING:
    from omnia_infer.server.services.admin import NodeService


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
