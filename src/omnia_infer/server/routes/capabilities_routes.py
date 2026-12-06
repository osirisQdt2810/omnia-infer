"""``/capabilities``: what this machine can run as a managed install."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from omnia_infer.managed import Capabilities, ManagedHome
from omnia_infer.server.serving import Gateway


class CapabilitiesRoutes:
    """The capability report, as the asking token sees it."""

    def __init__(self, gateway: Gateway, home: ManagedHome) -> None:
        self.gateway = gateway
        self.home = home

    def router(self) -> APIRouter:
        router = APIRouter()
        router.add_api_route("/capabilities", self.capabilities, methods=["GET"])
        return router

    async def capabilities(self, request: Request) -> JSONResponse:
        """What this machine can run as a managed install: each mode, why not where it cannot,
        the models per kind and mode, what is served, and whether this token may change it.
        Probing runs tools (nvidia-smi), so off the event loop."""
        admin = request.state.holder.admin
        gateway = self.gateway
        on_gpu = gateway.manager.on_gpu()
        report = await asyncio.to_thread(lambda: Capabilities.here(self.home).report(
            current_mode=gateway.mode, admin=admin, mode_error=gateway.mode_error,
            served=gateway.config, on_gpu=on_gpu))
        return JSONResponse(report)
