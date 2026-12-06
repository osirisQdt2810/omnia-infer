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
        """Every model's state (``on_gpu``: it computes on a GPU), the devices of every probe
        in use, the idle timeout in force, and the models on the GPU (``gpu``)."""
        gateway = self.gateway
        manager, settings = gateway.manager, gateway.settings
        devices = []
        for probe in manager.probes.values():
            try:
                devices += [d.to_dict() for d in probe.effective_devices()]
            except DeviceError as exc:
                devices.append({"error": str(exc)})
        models = manager.status()
        on_gpu = [engine_id for engine_id, state in models.items() if state["on_gpu"]]
        return JSONResponse({
            "models": models, "devices": devices,
            "idle_timeout_minutes": settings.idle_timeout_minutes,
            "gpu": {"models": on_gpu,
                    "running": [i for i in on_gpu if models[i]["running"]],
                    "idle_timeout_minutes": settings.idle_timeout_minutes_on("gpu")},
            "time": time.strftime("%F %T")})
