"""``ApiApp``: the FastAPI app — routers, the error model, the access guard, OpenAPI (§2.8)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import FastAPI

from omnia_infer.client.schemas.common import Health
from omnia_infer.server.api.policy import AccessGuard
from omnia_infer.server.api.policy.errors import ErrorHandlers
from omnia_infer.server.api.routes.admin import (
    ControlRouter,
    EnginesRouter,
    JobsRouter,
    MachineRouter,
    ModelLibraryRouter,
    SelectionRouter,
    SettingsRouter,
)
from omnia_infer.server.api.routes.openai import (
    AudioRouter,
    ChatRouter,
    CompletionsRouter,
    EmbeddingsRouter,
    ImagesRouter,
    ModelsRouter,
)

if TYPE_CHECKING:
    from omnia_infer.server.bootstrap.container import Container


#: What every route that reaches a model may answer while it cannot serve yet: documented once,
#: in the contract, for the clients that retry.
_RETRYABLE = {503: {"description": "Not now: model_not_ready, gpu_unavailable, engine_busy or "
                                   "queue_full (the error body's code). Retry-After says how "
                                   "many seconds to wait."}}


class ApiApp:
    def __init__(self, container: "Container") -> None:
        self.container = container

    def build(self) -> FastAPI:
        c = self.container
        app = FastAPI(title="omnia-infer", version=c.version,
                     docs_url="/docs" if c.public_docs else None,
                     redoc_url=None,
                     openapi_url="/openapi.json" if c.public_docs else None)
        ErrorHandlers.register(app)
        app.middleware("http")(AccessGuard(c.tokens, c.lockout))
        for routes in (
            MachineRouter(c.machine_service),
            ModelLibraryRouter(c.library_service, c.environment),
            EnginesRouter(c.engine_service, c.environment),
            SelectionRouter(c.selection_service, c.environment),
            JobsRouter(c.job_board),
            SettingsRouter(c.settings_service),
            ControlRouter(c.control_service),
            ModelsRouter(c.model_manager),
        ):
            app.include_router(routes.router())
        for routes in (
            ChatRouter(c.inference_service),
            CompletionsRouter(c.inference_service),
            EmbeddingsRouter(c.inference_service),
            AudioRouter(c.inference_service, c.voice_directory),
            ImagesRouter(c.inference_service),
        ):
            app.include_router(routes.router(), responses=_RETRYABLE)
        app.add_api_route("/health", self.health, methods=["GET"], response_model=Health)
        # A restarted gateway otherwise serves nothing until the next PUT /admin/selection
        # (§2.6): the saved selection, and a hand config's own [[models]], register again here.
        app.router.on_startup.append(self._restore_selection)
        app.router.on_startup.append(c.model_manager_start_reaper)
        app.router.on_shutdown.append(c.model_manager_shutdown)
        return app

    async def _restore_selection(self) -> None:
        self.container.restore_selection()

    async def health(self) -> Health:
        """No token needed: the server answers, and which version it is."""
        return Health(status="ok", version=self.container.version)
