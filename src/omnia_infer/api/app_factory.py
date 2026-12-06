"""``ApiApp``: the FastAPI app — routers, the error model, the access guard, OpenAPI (§2.8)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import FastAPI

from omnia_infer.api.admin import (
    ControlRouter,
    EnginesRouter,
    JobsRouter,
    MachineRouter,
    ModelLibraryRouter,
    SelectionRouter,
    SettingsRouter,
)
from omnia_infer.api.error_handlers import ErrorHandlers
from omnia_infer.api.legacy import V05Routes
from omnia_infer.api.openai import (
    AudioRouter,
    ChatRouter,
    CompletionsRouter,
    EmbeddingsRouter,
    ImagesRouter,
    ModelsRouter,
)
from omnia_infer.api.security import AccessGuard

if TYPE_CHECKING:
    from omnia_infer.bootstrap.container import Container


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
            ChatRouter(c.inference_service),
            CompletionsRouter(c.inference_service),
            EmbeddingsRouter(c.inference_service),
            AudioRouter(c.inference_service, c.voice_directory),
            ImagesRouter(c.inference_service),
            ModelsRouter(c.model_manager),
            V05Routes(c.machine_service, c.engine_service, c.library_service,
                     c.selection_service, c.control_service, c.settings_service, c.job_board,
                     c.environment, c.version),
        ):
            app.include_router(routes.router())
        app.add_api_route("/health", self._health, methods=["GET"])
        # A restarted gateway otherwise serves nothing until the next PUT /admin/selection
        # (§2.6): the saved selection, and a hand config's own [[models]], register again here.
        app.router.on_startup.append(self._restore_selection)
        app.router.on_startup.append(c.model_manager_start_reaper)
        app.router.on_shutdown.append(c.model_manager_shutdown)
        return app

    async def _restore_selection(self) -> None:
        self.container.restore_selection()

    @staticmethod
    async def _health() -> dict:
        return {"ok": True}
