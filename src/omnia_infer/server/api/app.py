"""``ApiApp``: the FastAPI app — routers, the error model, the access guard, the telemetry
middleware outside it, ``/health``, ``/metrics`` and OpenAPI (§2.8)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from fastapi import FastAPI
from fastapi.responses import PlainTextResponse

from omnia_infer.client.schemas.values import Health
from omnia_infer.core.telemetry import CONTENT_TYPE
from omnia_infer.server.api.dependencies import ApiDependencies
from omnia_infer.server.api.policy import AccessGuard, SocketGuard
from omnia_infer.server.api.policy.errors import ErrorHandlers
from omnia_infer.server.api.routes.admin import (
    ControlRouter,
    EnginesRouter,
    JobsRouter,
    MachineRouter,
    ModelLibraryRouter,
    NodesRouter,
    SettingsRouter,
    TenantsRouter,
)
from omnia_infer.server.api.routes.openai import (
    AudioRouter,
    ChatRouter,
    CompletionsRouter,
    EmbeddingsRouter,
    ImagesRouter,
    ModelsRouter,
)
from omnia_infer.server.api.telemetry import RouteLabel, TelemetryMiddleware

if TYPE_CHECKING:
    from omnia_infer.server.bootstrap.container import Container
    from omnia_infer.server.services.inference import InferenceService, VoiceDirectory
    from omnia_infer.server.services.speech.sound_alikes import SoundAlikeTable


#: What every route that reaches a model may answer while it cannot serve yet: documented once,
#: in the contract, for the clients that retry.
_RETRYABLE = {503: {"description": "Not now: model_not_ready (still loading, or waiting for "
                                   "room to load), gpu_unavailable, engine_busy or queue_full "
                                   "(the error body's code). Retry-After says how many seconds "
                                   "to wait."},
              404: {"description": "model_not_installed: the model is not installed in the "
                                   "mode asked for (X-Omnia-Mode), or in any mode it runs in "
                                   "here."}}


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
        access = AccessGuard(c.tokens, c.lockout, tenancy=c.tenancy)
        app.middleware("http")(access)
        app.add_middleware(SocketGuard, guard=access)
        for routes in (
            MachineRouter(c.machine_service),
            ModelLibraryRouter(c.library_service, c.environment),
            EnginesRouter(c.engine_service, c.environment),
            JobsRouter(c.job_board),
            SettingsRouter(c.settings_service),
            ControlRouter(c.control_service),
            NodesRouter(c.node_service),
            TenantsRouter(c.tenant_service),
            ModelsRouter(c.installed_models),
        ):
            app.include_router(routes.router())
        self.inference_routes(app, c.inference_service, c.voice_directory, c.sound_alikes)
        app.add_api_route("/health", self.health, methods=["GET"], response_model=Health)
        app.add_api_route("/metrics", self.metrics, methods=["GET"],
                          response_class=PlainTextResponse,
                          responses={200: {"description": "Prometheus text, format 0.0.4.",
                                           "content": {"text/plain": {}}}})
        # Added last, so outermost: a request the guard refuses is counted and carries its id.
        app.add_middleware(TelemetryMiddleware, metrics=c.gateway_metrics,
                           routes=RouteLabel(app), tenants=c.tenant_metrics)
        # Every installed catalog model is registered when a request first names it; a hand
        # config's own [[models]] register here, at start.
        app.router.on_startup.append(self._register_hand_models)
        app.router.on_startup.append(c.model_manager_start_reaper)
        # --agents per-gpu: the agent processes (nothing in one process).
        app.router.on_startup.append(c.start_agents)
        # The engines' KV events into the routers, in process (none from engines that publish
        # none: nothing is followed on a desktop).
        app.router.on_startup.append(c.start_kv)
        # Tenancy: the usage books written every minute (nothing without [tenants]).
        app.router.on_startup.append(c.start_books)
        app.router.on_shutdown.append(c.model_manager_shutdown)
        return app

    @staticmethod
    def inference_routes(app: FastAPI, inference: "InferenceService",
                         voices: Optional["VoiceDirectory"],
                         sound_alikes: Optional["SoundAlikeTable"] = None) -> None:
        """The ``/v1`` routes that reach a model, on ``app``: what every gateway process
        serves (``voices`` and ``sound_alikes``: where ``GET /v1/audio/voices`` and ``GET
        /v1/audio/neighbours`` read, None where no GET is served)."""
        for routes in (
            ChatRouter(inference),
            CompletionsRouter(inference),
            EmbeddingsRouter(inference),
            AudioRouter(inference, voices, sound_alikes),
            ImagesRouter(inference),
        ):
            app.include_router(routes.router(), responses=_RETRYABLE,
                               dependencies=[ApiDependencies.mode_header()])

    async def _register_hand_models(self) -> None:
        self.container.register_hand_models()

    async def health(self) -> Health:
        """No token needed: the server answers, and which version it is."""
        return Health(status="ok", version=self.container.version)

    async def metrics(self) -> PlainTextResponse:
        """Any valid token: the gateway's metrics, as Prometheus text. Requests, their waits
        and durations, loads, placements and refusals, by route, model and mode; and the load
        the gateway counts right now."""
        return PlainTextResponse(await self.container.render_metrics(), media_type=CONTENT_TYPE)
