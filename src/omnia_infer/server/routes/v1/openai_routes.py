"""``/v1/...``: everything OpenAI-shaped, routed to the model of the kind it is for.

What a client may rely on:
https://github.com/osirisQdt2810/omnia/blob/main/docs/guidance/local-server/server-contract.md
"""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse

from omnia_infer.forms import MAX_BODY_BYTES, CappedBody, MultipartForm
from omnia_infer.server.error_response import ErrorResponse
from omnia_infer.server.routes.v1.engine_proxy import EngineProxy
from omnia_infer.server.routes.v1.requested_model import RequestedModel
from omnia_infer.server.routes.v1.v1_endpoints import V1Endpoints
from omnia_infer.server.serving import Gateway, ModelManager, ModelNotServed


class OpenAIRoutes:
    """The ``/v1`` catch-all: the model listing, and every request a model answers."""

    def __init__(self, gateway: Gateway, endpoints: V1Endpoints | None = None) -> None:
        self.gateway = gateway
        self.endpoints = endpoints or V1Endpoints.default()

    def router(self) -> APIRouter:
        router = APIRouter()
        router.add_api_route("/v1/{path:path}", self.v1, methods=["GET", "POST"])
        return router

    async def v1(self, path: str, request: Request) -> Response:
        """Everything OpenAI-shaped, routed on the path's segments.

        Empty segments are dropped: Omnia asks for ``<base>/models``, and a Base URL typed with
        a trailing slash makes that ``/v1//models``. Dot segments are refused, not resolved:
        forwarded, ``/v1/%2e%2e/metrics`` walks out of /v1 into the engine's own endpoints.
        """
        segments = [s for s in path.split("/") if s]
        if "." in segments or ".." in segments:
            return ErrorResponse(400, "a path may not contain '.' or '..' segments",
                                 "invalid_request")
        # Nothing is served at /v1/ itself, and of images and audio one path each.
        if not segments:
            return ErrorResponse(404, "nothing is served at /v1/ itself", "not_found")
        async with self.gateway.using() as manager:
            if segments[0] == "models":
                return self._models(manager, "/".join(segments[1:]))
            refused = self.endpoints.refusal(segments)
            if refused is not None:
                return refused
            kind = self.endpoints.kind_of(segments)
            body = await CappedBody().read(request)
            if body is None:
                return ErrorResponse(413, f"the request is over "
                                          f"{MAX_BODY_BYTES // (1024 * 1024)} MB", "too_large")
            content_type = request.headers.get("content-type", "")
            if MultipartForm.is_multipart(content_type):
                # A form may be a 120 MB recording: read off the event loop.
                model = await asyncio.to_thread(RequestedModel.of, body, content_type)
            else:
                model = RequestedModel.of(body, content_type)
            try:
                engine = manager.route(kind, model)
            except ModelNotServed as exc:
                # Never another model in its place: the client would show its answer as the
                # model it asked for.
                return ErrorResponse(404, str(exc), "model_not_served")
            if engine is None:
                return ErrorResponse(501, f"no {kind} model is set up on this server yet; an "
                                          "admin can choose one (PUT /setup, or omnia-infer "
                                          "init)", "not_configured")
            return await EngineProxy(manager).forward(engine, request, body,
                                                      "/v1/" + "/".join(segments))

    @staticmethod
    def _models(manager: ModelManager, wanted: str) -> JSONResponse:
        """``/v1/models`` and ``/v1/models/<id>``, answered from config WITHOUT starting
        anything: clients call them to check a connection, and a cold start for that would burn
        a minute and a GPU."""
        listing = manager.listing()
        if not wanted:
            return JSONResponse({"object": "list", "data": listing})
        for entry in listing:
            if entry["id"] == wanted:
                return JSONResponse(entry)
        return ErrorResponse(404, f"no model called {wanted!r} on this gateway", "not_found")
