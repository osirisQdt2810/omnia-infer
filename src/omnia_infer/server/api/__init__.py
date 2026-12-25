"""Layer 5: HTTP only — one error model, one access guard, one router per resource (§2.8).
Reaches the inference layers only through ``server.services`` (``TYPE_CHECKING`` annotations
aside).

    app.py           ApiApp: the FastAPI app — every router, the error model, the access guard
    dependencies.py  ApiDependencies: a request's token/scope, resolved once per route
    telemetry.py     TelemetryMiddleware, RouteLabel: the request id, the request metrics and
                     the access line, outermost
    agent_app.py     AgentApp, ListenerSplit: the agents' own loopback listener
                     (``--agents per-gpu``), and which app a connection reaches by its port
    gateway_worker.py  GatewayWorkerApp, PathSplit: a gateway worker process's own app (the
                     ``/v1`` routes that reach a model, ``/health``) and what it relays (0.18)
    audio_socket.py  AudioSocket: one live audio WebSocket served, whichever stream it is
    policy/          who may call what, and how a refusal looks
    routes/          the routers: openai/ (``/v1``) and admin/ (``/admin``)
"""

from omnia_infer.server.api.agent_app import AgentApp, ListenerSplit
from omnia_infer.server.api.app import ApiApp
from omnia_infer.server.api.audio_socket import AudioSocket
from omnia_infer.server.api.dependencies import ApiDependencies
from omnia_infer.server.api.telemetry import RouteLabel, TelemetryMiddleware

__all__ = ["AgentApp", "ApiApp", "ApiDependencies", "AudioSocket", "ListenerSplit", "RouteLabel",
           "TelemetryMiddleware"]
