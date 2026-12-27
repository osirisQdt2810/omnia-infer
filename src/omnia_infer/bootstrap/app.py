"""``ApiApp``: the FastAPI app — routers, the error model, the access guard, the telemetry
middleware outside it, ``/health``, ``/metrics`` and OpenAPI (§2.8)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import FastAPI
from fastapi.responses import PlainTextResponse

from omnia_infer.client.schemas.values import Health
from omnia_infer.coordinator.admin.control.routes import ControlRouter
from omnia_infer.coordinator.admin.engines.routes import EnginesRouter
from omnia_infer.coordinator.admin.jobs.routes import JobsRouter
from omnia_infer.coordinator.admin.machine.routes import MachineRouter
from omnia_infer.coordinator.admin.models.routes import ModelLibraryRouter
from omnia_infer.coordinator.admin.nodes.routes import NodesRouter
from omnia_infer.coordinator.admin.settings.routes import SettingsRouter
from omnia_infer.coordinator.admin.tenants.routes import TenantsRouter
from omnia_infer.core.telemetry import CONTENT_TYPE
from omnia_infer.gateway.api.app import add_inference_routes, permissions
from omnia_infer.gateway.api.openai.models import ModelsRouter
from omnia_infer.gateway.api.policy import AccessGuard, SocketGuard
from omnia_infer.gateway.api.policy.errors import ErrorHandlers
from omnia_infer.gateway.api.telemetry import RouteLabel, TelemetryMiddleware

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
        access = AccessGuard(c.tokens, c.lockout, permissions(), tenancy=c.tenancy)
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
        add_inference_routes(app, c.inference_service, c.voice_directory, c.sound_alikes)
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
