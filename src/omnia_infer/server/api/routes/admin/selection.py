"""``SelectionRouter``: ``GET``/``PUT /admin/selection`` — a pick fetches missing weights
(§2.6)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import APIRouter

from omnia_infer.client.schemas.admin.jobs import Job
from omnia_infer.client.schemas.admin.selection import Selection, SelectionUpdate
from omnia_infer.client.schemas.common import Scope
from omnia_infer.server.api.dependencies import ApiDependencies

if TYPE_CHECKING:
    from omnia_infer.devices.machine import Environment
    from omnia_infer.server.services.admin import SelectionService


class SelectionRouter:
    def __init__(self, selection: "SelectionService", environment: "Environment") -> None:
        self.selection = selection
        self.environment = environment

    def router(self) -> APIRouter:
        router = APIRouter()
        router.add_api_route("/admin/selection", self.get_selection, methods=["GET"],
                             response_model=Selection)
        router.add_api_route("/admin/selection", self.put_selection, methods=["PUT"],
                             response_model=Job, status_code=202,
                             dependencies=[ApiDependencies.require(Scope.ADMIN)])
        return router

    async def get_selection(self) -> Selection:
        return self.selection.current()

    async def put_selection(self, body: SelectionUpdate) -> Job:
        return self.selection.update(body, self.environment).to_schema()
