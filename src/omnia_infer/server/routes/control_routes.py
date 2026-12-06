"""``/settings``, ``/warm`` and ``/stop``: what any token may change while the gateway runs.

``/stop`` and the idle timeout act on every model, or on one kind of device's alone: ``gpu`` is
the models that compute on a GPU (:attr:`~omnia_infer.engines.Engine.on_gpu`), ``cpu`` the rest.
"""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from omnia_infer.server.error_response import ErrorResponse
from omnia_infer.server.routes.json_body import JsonBody
from omnia_infer.server.serving import Gateway
from omnia_infer.server.settings import DEVICES


class ControlRoutes:
    """The idle timeout, starting models ahead of use, and handing every device back."""

    def __init__(self, gateway: Gateway) -> None:
        self.gateway = gateway

    def router(self) -> APIRouter:
        router = APIRouter()
        router.add_api_route("/settings", self.get_settings, methods=["GET"])
        router.add_api_route("/settings", self.put_settings, methods=["PUT"])
        router.add_api_route("/warm", self.warm, methods=["POST"])
        router.add_api_route("/stop", self.stop, methods=["POST"])
        return router

    async def get_settings(self) -> JSONResponse:
        """The idle timeout in force, and the config file's value it defaults to."""
        return JSONResponse(self.gateway.settings.to_dict())

    async def put_settings(self, request: Request) -> JSONResponse:
        """Set ``{"idle_timeout_minutes": N}``, 1 <= N <= 1440, fractions allowed: every
        model's; with ``"device": "gpu"`` (or ``"cpu"``), only the models on that device's.

        Takes effect on the reaper's next tick, no restart, and is kept in
        ``state/settings.json`` across one. Anything else in the body is a 400 naming the range.
        """
        try:
            body = await request.json()
        except ValueError:
            body = None
        try:
            self.gateway.settings.update(body)
        except ValueError as exc:
            return ErrorResponse(400, str(exc), "bad_request")
        return JSONResponse(self.gateway.settings.to_dict())

    async def warm(self, request: Request) -> JSONResponse:
        """Start models now and return at once (202); poll /status to see them become ready."""
        body = await JsonBody.read(request)
        kinds = body.get("kinds") or (["text"] if body.get("images") is False else ["text", "image"])
        if not isinstance(kinds, list) or not all(isinstance(k, str) for k in kinds):
            return ErrorResponse(400, '"kinds" must be a list such as ["text", "image"]',
                                 "bad_request")
        async with self.gateway.using() as manager:
            return JSONResponse({"warming": manager.warm(kinds), "models": manager.status()},
                                status_code=202)

    async def stop(self, request: Request) -> JSONResponse:
        """Hand the devices back now, without waiting out the idle timer: every one, or with
        ``{"device": "gpu"}`` only the GPU (the models that compute there; a speech model on
        the CPU keeps serving), or ``"cpu"`` only the others. The idle timeout itself is
        unchanged: the next request starts its model again."""
        body = await JsonBody.read(request)
        device = body.get("device")
        if device not in (None, *DEVICES):
            return ErrorResponse(400, '"device" must be "gpu" or "cpu", or left out for every '
                                 "model", "bad_request")
        async with self.gateway.using() as manager:
            stopped = await manager.stop_all("asked to stop", device=device)
        return JSONResponse({"stopped": True, "device": device or "all", "models": stopped})
