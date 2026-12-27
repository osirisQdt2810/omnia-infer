"""The coordinator's control listener (``serve --agents per-gpu``): the agent processes of this
host dial it on a loopback port of its own, a second socket of the same server, and nothing else
reaches it. The public app, its access guard and its OpenAPI never see an agent call.

Holds: ``AgentApp`` (the control app: the agent protocol's calls, nothing more) and
``ListenerSplit`` (which app a connection reaches, by the local port it came in on).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from omnia_infer.coordinator.agents.listener.control import AgentDenied

if TYPE_CHECKING:
    from starlette.types import ASGIApp, Receive, Scope, Send

    from omnia_infer.coordinator.agents.listener.control import AgentControl

#: Connect's error code for an HTTP status the control app answers itself.
_CONNECT_CODES = {404: "not_found", 405: "unimplemented", 400: "invalid_argument"}


class AgentApp:
    """Every call is a ``POST`` of proto3 JSON to its Connect path; any refusal is a Connect
    error body. No docs, no OpenAPI, no middleware: the agents are its only callers."""

    def __init__(self, control: "AgentControl") -> None:
        self.control = control

    def build(self) -> FastAPI:
        app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
        app.add_api_route("/{path:path}", self._call, methods=["POST"])
        app.add_exception_handler(StarletteHTTPException, self._refused)
        return app

    async def _call(self, path: str, request: Request) -> JSONResponse:
        try:
            reply = await self.control.call("/" + path, request.headers.get("authorization", ""),
                                            await request.body())
        except AgentDenied as denied:
            return JSONResponse(denied.body(), status_code=denied.status)
        return JSONResponse(reply)

    @staticmethod
    async def _refused(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = _CONNECT_CODES.get(exc.status_code, "unknown")
        return JSONResponse({"code": code, "message": str(exc.detail)},
                            status_code=exc.status_code)


class ListenerSplit:
    """One server, two listeners: a connection on ``agents_port`` reaches ``agents``, any other
    (and the lifespan, so the gateway starts and stops as before) reaches ``public``."""

    def __init__(self, public: "ASGIApp", agents: "ASGIApp", agents_port: int) -> None:
        self.public = public
        self.agents = agents
        self.agents_port = agents_port

    async def __call__(self, scope: "Scope", receive: "Receive", send: "Send") -> None:
        server = scope.get("server") if scope["type"] in ("http", "websocket") else None
        if server is not None and server[1] == self.agents_port:
            await self.agents(scope, receive, send)
            return
        await self.public(scope, receive, send)
