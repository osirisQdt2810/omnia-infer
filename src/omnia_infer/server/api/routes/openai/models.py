"""``ModelsRouter``: ``GET /v1/models[/{id}]`` — from config, without starting anything."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import APIRouter
from omnia_infer_client.schemas.openai.models import ModelList, ModelObject

from omnia_infer.core.errors import NotFound

if TYPE_CHECKING:
    from omnia_infer.inference.serving import ModelManager


class ModelsRouter:
    def __init__(self, model_manager: "ModelManager") -> None:
        self.model_manager = model_manager

    def router(self) -> APIRouter:
        router = APIRouter()
        router.add_api_route("/v1/models", self.list_models, methods=["GET"],
                             response_model=ModelList)
        router.add_api_route("/v1/models/{model_id}", self.one_model, methods=["GET"],
                             response_model=ModelObject)
        return router

    async def list_models(self) -> ModelList:
        return ModelList(data=tuple(ModelObject(**entry) for entry in
                                   self.model_manager.listing()))

    async def one_model(self, model_id: str) -> ModelObject:
        for entry in self.model_manager.listing():
            if entry["id"] == model_id:
                return ModelObject(**entry)
        raise NotFound(f"no model called {model_id!r} on this gateway")
