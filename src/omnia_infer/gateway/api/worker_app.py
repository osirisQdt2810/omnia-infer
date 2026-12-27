"""A gateway worker process's app (0.18, D27): the public requests that reach a model, served
here; everything else passed on to the supervisor.

Holds: ``GatewayWorkerApp`` (the hot app: the error model, the access guard, the ``/v1`` routes that
reach a model and ``/health``, under the same telemetry middleware as the gateway's own app,
so each answer is the one a single process gives) and ``PathSplit`` (which requests the hot app
takes: each of its ``POST /v1/...`` routes and ``GET /health``; any other request goes to the
relay, which bypasses the worker's middleware: the supervisor's own guard, lockout and telemetry
see it).

The worker's lockout counts only the wrong tokens it sees itself: a client on one keep-alive
connection stays on one worker (documented; a shared lockout is a follow-up).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Optional

from fastapi import FastAPI

from omnia_infer.client.schemas.values import Health
from omnia_infer.gateway.api.app import add_inference_routes, permissions
from omnia_infer.gateway.api.policy import AccessGuard, SocketGuard
from omnia_infer.gateway.api.policy.errors import ErrorHandlers
from omnia_infer.gateway.api.telemetry import RouteLabel, TelemetryMiddleware

if TYPE_CHECKING:
    from starlette.types import ASGIApp, Receive, Scope, Send

    from omnia_infer.core.home.tokens import TokenStore
    from omnia_infer.gateway.api.policy.limits import Lockout
    from omnia_infer.gateway.metrics import GatewayMetrics
    from omnia_infer.gateway.pipeline.inference import InferenceService
    from omnia_infer.gateway.quota.metrics import TenantMetrics


class GatewayWorkerApp:
    """The routes a gateway worker serves itself."""

    def __init__(self, inference: "InferenceService", tokens: "TokenStore", lockout: "Lockout",
                 metrics: "GatewayMetrics", *, version: str, tenancy: bool = False,
                 tenant_metrics: Optional["TenantMetrics"] = None) -> None:
        self.inference = inference
        self.tokens = tokens
        self.lockout = lockout
        self.metrics = metrics
        self.version = version
        self.tenancy = tenancy
        self.tenant_metrics = tenant_metrics

    def build(self) -> FastAPI:
        app = FastAPI(title="omnia-infer", version=self.version, docs_url=None, redoc_url=None,
                      openapi_url=None)
        ErrorHandlers.register(app)
        access = AccessGuard(self.tokens, self.lockout, permissions(), tenancy=self.tenancy)
        app.middleware("http")(access)
        app.add_middleware(SocketGuard, guard=access)
        add_inference_routes(app, self.inference, None)
        app.add_api_route("/health", self.health, methods=["GET"], response_model=Health)
        app.add_middleware(TelemetryMiddleware, metrics=self.metrics, routes=RouteLabel(app),
                           tenants=self.tenant_metrics)
        return app

    async def health(self) -> Health:
        """No token needed: the server answers, and which version it is."""
        return Health(status="ok", version=self.version)


class PathSplit:
    """``hot``'s own routes to ``hot`` (its ``POST /v1/...`` ones and ``GET /health``), every
    other request to ``relay``; ``on_request()`` is told of each request taken."""

    def __init__(self, hot: "ASGIApp", relay: "ASGIApp", routes: frozenset[tuple[str, str]],
                 on_request: Callable[[], None] = lambda: None) -> None:
        self.hot = hot
        self.relay = relay
        self.routes = routes
        self.on_request = on_request

    @classmethod
    def of(cls, app: FastAPI, relay: "ASGIApp",
           on_request: Callable[[], None] = lambda: None) -> PathSplit:
        """``app`` (a :class:`GatewayWorkerApp`'s) and ``relay``, split by ``app``'s own routes (its
        contract: every route it documents)."""
        paths = app.openapi().get("paths", {})
        routes = frozenset((method.upper(), path) for path, operations in paths.items()
                           for method in operations
                           if (method == "post" and path.startswith("/v1/"))
                           or (method == "get" and path == "/health"))
        return cls(app, relay, routes, on_request)

    async def __call__(self, scope: "Scope", receive: "Receive", send: "Send") -> None:
        if scope["type"] != "http":
            await self.hot(scope, receive, send)
            return
        self.on_request()
        if (scope.get("method", ""), scope.get("path", "")) in self.routes:
            await self.hot(scope, receive, send)
        else:
            await self.relay(scope, receive, send)
