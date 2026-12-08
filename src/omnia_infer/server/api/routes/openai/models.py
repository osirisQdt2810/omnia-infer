"""``ModelsRouter``: ``GET /v1/models[/{id}]`` — every installed model a request may name, the
modes it may name it in, and those it runs in now; listing never starts anything."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import APIRouter

from omnia_infer.client.schemas.openai.models import ModelList, ModelObject
from omnia_infer.core.errors import NotFound

if TYPE_CHECKING:
    from omnia_infer.server.services.installed_models import InstalledModels


class ModelsRouter:
    def __init__(self, installed_models: "InstalledModels") -> None:
        self.installed_models = installed_models

    def router(self) -> APIRouter:
        router = APIRouter()
        router.add_api_route("/v1/models", self.list_models, methods=["GET"],
                             response_model=ModelList)
        router.add_api_route("/v1/models/{model_id}", self.one_model, methods=["GET"],
                             response_model=ModelObject)
        return router

    async def list_models(self) -> ModelList:
        return ModelList(data=tuple(self.installed_models.listing()))

    async def one_model(self, model_id: str) -> ModelObject:
        for model in self.installed_models.listing():
            if model.id == model_id:
                return model
        raise NotFound(f"no model called {model_id!r} is installed on this gateway")
