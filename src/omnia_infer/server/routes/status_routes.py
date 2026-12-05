"""``/health`` and ``/status``: whether the gateway is up, and what it is doing."""

from __future__ import annotations

import time

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from omnia_infer.devices import DeviceError
from omnia_infer.server.serving import Gateway


class StatusRoutes:
    """Liveness without a token, and every model's state with one."""

    def __init__(self, gateway: Gateway) -> None:
        self.gateway = gateway

    def router(self) -> APIRouter:
        router = APIRouter()
        router.add_api_route("/health", self.health, methods=["GET"])
        router.add_api_route("/status", self.status, methods=["GET"])
        return router

    async def health(self) -> JSONResponse:
        """Liveness only: no token, and nothing in it worth having."""
        return JSONResponse({"ok": True})

    async def status(self) -> JSONResponse:
        """Every model's state, the devices, and the idle timeout in force."""
        gateway = self.gateway
        try:
            devices = [d.to_dict() for d in gateway.probe.effective_devices()]
        except DeviceError as exc:
            devices = [{"error": str(exc)}]
        return JSONResponse({"models": gateway.manager.status(), "devices": devices,
                             "idle_timeout_minutes": gateway.settings.idle_timeout_minutes,
                             "time": time.strftime("%F %T")})
