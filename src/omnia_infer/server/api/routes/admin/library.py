"""``ModelLibraryRouter``: ``GET /admin/models[/{id}]`` (any token; a use-only one sees what it
can use), ``POST .../prepare``, ``POST .../fetch``, ``DELETE /admin/models/{id}`` (admin)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from fastapi import APIRouter, Request

from omnia_infer.client.schemas.admin.jobs import Job
from omnia_infer.client.schemas.admin.library import (
    FetchRequest,
    LibraryListing,
    LibraryModel,
    PrepareRequest,
)
from omnia_infer.core.errors import Forbidden, NotFound
from omnia_infer.server.api.dependencies import ApiDependencies
from omnia_infer.server.services.tenancy.tokens import Permission

if TYPE_CHECKING:
    from omnia_infer.devices.machine import Environment
    from omnia_infer.server.services.admin import ModelLibraryService


class ModelLibraryRouter:
    def __init__(self, library: "ModelLibraryService", environment: "Environment") -> None:
        self.library = library
        self.environment = environment

    def router(self) -> APIRouter:
        router = APIRouter()
        router.add_api_route("/admin/models", self.list_models, methods=["GET"],
                             response_model=LibraryListing)
        router.add_api_route("/admin/models/{model_id}", self.one_model, methods=["GET"],
                             response_model=LibraryModel)
        router.add_api_route("/admin/models/{model_id}/prepare", self.prepare, methods=["POST"],
                             response_model=Job, status_code=202,
                             dependencies=[ApiDependencies.require(Permission.MODELS_MANAGE)])
        router.add_api_route("/admin/models/{model_id}/fetch", self.fetch, methods=["POST"],
                             response_model=Job, status_code=202,
                             dependencies=[ApiDependencies.require(Permission.MODELS_MANAGE)])
        router.add_api_route("/admin/models/{model_id}", self.remove, methods=["DELETE"],
                             response_model=Job, status_code=202,
                             dependencies=[ApiDependencies.require(Permission.MODELS_MANAGE)])
        return router

    async def list_models(self, request: Request, kind: str = "", mode: str = "",
                          prepared: Optional[bool] = None, all: bool = False,  # noqa: A002
                          diagnostics: bool = False) -> LibraryListing:
        """Every model this server may offer here, per mode: support, env, weights, what runs
        and where. A token without the ``admin`` scope sees only each model's installed and
        supported modes (``can_manage`` false)."""
        self._require_admin_for_diagnostics(request, diagnostics)
        return self.library.list(self.environment, kind=kind, mode=mode, prepared=prepared,
                                 show_all=all, diagnostics=diagnostics,
                                 admin=request.state.holder.admin)

    async def one_model(self, model_id: str, request: Request,
                        diagnostics: bool = False) -> LibraryModel:
        self._require_admin_for_diagnostics(request, diagnostics)
        try:
            return self.library.model(model_id, self.environment, diagnostics=diagnostics,
                                      admin=request.state.holder.admin)
        except KeyError:
            raise NotFound(f"no model called {model_id!r}") from None

    @staticmethod
    def _require_admin_for_diagnostics(request: Request, diagnostics: bool) -> None:
        """``?diagnostics=true`` names an engine (``BackendInfo``, D6): only an admin token
        may ask for it."""
        if diagnostics and not request.state.holder.admin:
            raise Forbidden("diagnostics needs an admin token")

    async def prepare(self, model_id: str, body: PrepareRequest, _request: Request) -> Job:
        return self.library.prepare(model_id, body.modes, self.environment).to_schema()

    async def fetch(self, model_id: str, body: FetchRequest) -> Job:
        """Download a model's weights for ``mode``; once done, a request naming it in that mode
        loads it. Its engine's env must be prepared for the mode first (``409
        model_not_prepared``)."""
        return self.library.fetch(model_id, body.mode, self.environment).to_schema()

    async def remove(self, model_id: str, mode: str = "", part: str = "all") -> Job:
        """Remove a model's ``weights``, its ``env`` or ``all`` (both), in ``mode`` or every
        mode. Weights serve every mode: removing them stops the model in each mode it runs in
        first, and the job reports what was freed (``freed_mib``). The env is its ENGINE's for
        that mode, shared by every model that resolves to the same engine there (every Whisper
        size, say): removing it stops each of them in that mode and leaves all of them not
        prepared."""
        return self.library.remove(model_id, self.environment, mode=mode or None,
                                   part=part).to_schema()
