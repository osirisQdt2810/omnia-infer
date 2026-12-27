"""``EnginesRouter``: ``GET /admin/engines`` — read-only diagnostics, never the learner's UI
(D6)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import APIRouter

from omnia_infer.client.schemas.admin.engines import EngineInfo

if TYPE_CHECKING:
    from omnia_infer.coordinator.admin.engines.service import EngineService
    from omnia_infer.core.devices.compatibility.environment import Environment


class EnginesRouter:
    def __init__(self, engines: "EngineService", environment: "Environment") -> None:
        self.engines = engines
        self.environment = environment

    def router(self) -> APIRouter:
        router = APIRouter()
        router.add_api_route("/admin/engines", self.list_engines, methods=["GET"],
                             response_model=list[EngineInfo])
        return router

    async def list_engines(self) -> list[EngineInfo]:
        return self.engines.list(self.environment)
