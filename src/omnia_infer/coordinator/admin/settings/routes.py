"""``SettingsRouter``: ``GET``/``PUT /admin/settings`` (0.5's rule: PUT stays any token)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import APIRouter

from omnia_infer.client.schemas.admin.settings import ServerSettings

if TYPE_CHECKING:
    from omnia_infer.coordinator.admin.settings.service import SettingsService


class SettingsRouter:
    def __init__(self, settings: "SettingsService") -> None:
        self.settings = settings

    def router(self) -> APIRouter:
        router = APIRouter()
        router.add_api_route("/admin/settings", self.get_settings, methods=["GET"],
                             response_model=ServerSettings)
        router.add_api_route("/admin/settings", self.put_settings, methods=["PUT"],
                             response_model=ServerSettings)
        return router

    async def get_settings(self) -> ServerSettings:
        return self.settings.get()

    async def put_settings(self, body: ServerSettings) -> ServerSettings:
        return self.settings.update(body)
