"""``V05Routes``: 0.3-0.5 Omnia's own paths — ``/capabilities``, ``GET``/``PUT /setup``,
``DELETE /setup/job``, ``/status``, ``/settings``, ``/warm``, ``/stop`` — kept for one release
(§2.8, ``docs/setup-api.md``'s successor serves every current client under
``/admin/*``/``/v1/*``).

Nothing here is a second source of truth: every route reads the SAME services ``/admin/*``
does, through the translations in :mod:`v05_capabilities`/:mod:`v05_setup`. 0.5's own ``/v1``
paths need no alias — their shape has not changed (``CHANGELOG.md``'s 0.6.0 entry).
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, Optional

from fastapi import APIRouter, Request

from omnia_infer.api.error_handlers import ErrorResponse
from omnia_infer.api.legacy.v05_capabilities import V05Capabilities
from omnia_infer.api.legacy.v05_error_map import V05Refused, to_v05_code
from omnia_infer.api.legacy.v05_setup import V05Setup
from omnia_infer.services.failures import InferFailure

if TYPE_CHECKING:
    from omnia_infer.auth import TokenHolder
    from omnia_infer.environment import Environment
    from omnia_infer.services.admin import (
        ControlService,
        EngineService,
        MachineService,
        ModelLibraryService,
        SelectionService,
        SettingsService,
    )
    from omnia_infer.services.jobs import JobBoard


class V05Routes:
    def __init__(self, machine: "MachineService", engines: "EngineService",
                library: "ModelLibraryService", selection: "SelectionService",
                control: "ControlService", settings: "SettingsService", job_board: "JobBoard",
                environment: "Environment", version: str) -> None:
        self.caps = V05Capabilities(machine, engines, library, selection, version)
        self.setup = V05Setup(job_board)
        self.selection = selection
        self.control = control
        self.settings = settings
        self.environment = environment

    def router(self) -> APIRouter:
        router = APIRouter(tags=["0.5 compatibility"])
        router.add_api_route("/capabilities", self.capabilities, methods=["GET"])
        router.add_api_route("/setup", self.get_setup, methods=["GET"])
        router.add_api_route("/setup", self.put_setup, methods=["PUT"], status_code=202)
        router.add_api_route("/setup/job", self.cancel_setup, methods=["DELETE"])
        router.add_api_route("/status", self.status, methods=["GET"])
        router.add_api_route("/settings", self.get_settings, methods=["GET"])
        router.add_api_route("/settings", self.put_settings, methods=["PUT"])
        router.add_api_route("/warm", self.warm, methods=["POST"], status_code=202)
        router.add_api_route("/stop", self.stop, methods=["POST"])
        return router

    async def capabilities(self, request: Request) -> dict:
        holder: Optional["TokenHolder"] = getattr(request.state, "holder", None)
        return self.caps.build(self.environment, holder)

    async def get_setup(self) -> dict:
        return self.setup.status(self.caps.selection_payload(self.selection.current()))

    async def put_setup(self, body: dict) -> Any:
        try:
            parsed = V05Setup.parse_update(body)
            job = self.selection.update(parsed, self.environment)
        except InferFailure as exc:
            return ErrorResponse(exc.status, exc.message, to_v05_code(exc.code))
        return {"job": {"id": job.id, "state": "fetching"}}

    async def cancel_setup(self) -> dict:
        try:
            return self.setup.cancel()
        except V05Refused as exc:
            return ErrorResponse(exc.status, exc.message, exc.code)

    async def status(self) -> dict:
        state = self.control.model_manager.status()
        idle = self.settings.get().idle
        on_gpu = [model_id for model_id, s in state.items() if s.get("on_gpu")]
        return {
            "models": {model_id: self._model_state(s) for model_id, s in state.items()},
            "devices": [],
            "idle_timeout_minutes": idle.minutes,
            "gpu": {"models": on_gpu,
                   "running": [m for m in on_gpu if self._model_state(state[m])["running"]],
                   "idle_timeout_minutes": idle.by_device.get("gpu", idle.minutes)},
            "time": time.strftime("%F %T"),
        }

    async def get_settings(self) -> dict:
        return self._settings_payload()

    async def put_settings(self, body: dict) -> Any:
        import dataclasses

        from omnia_infer_client.schemas.admin.settings import IdlePolicy

        minutes = body.get("idle_timeout_minutes")
        if not isinstance(minutes, (int, float)) or isinstance(minutes, bool):
            return ErrorResponse(400, "idle_timeout_minutes must be a number", "bad_request")
        device = body.get("device")
        settings = self.settings.get()
        if isinstance(device, str) and device:
            by_device = {**settings.idle.by_device, device: float(minutes)}
            idle = IdlePolicy(minutes=settings.idle.minutes, by_device=by_device)
        else:
            idle = IdlePolicy(minutes=float(minutes), by_device=settings.idle.by_device)
        try:
            # SettingsService.update() itself refuses 1..1440 (a use-only key's own denial of
            # service, D7): no code translation needed, bad_request is already 0.5's own word.
            self.settings.update(dataclasses.replace(settings, idle=idle))
        except InferFailure as exc:
            return ErrorResponse(exc.status, exc.message, exc.code)
        return self._settings_payload()

    async def warm(self, body: Optional[dict] = None) -> dict:
        models = (body or {}).get("models")
        warming = await self.control.warm(models if isinstance(models, list) else [])
        return {"warming": warming}

    async def stop(self, body: Optional[dict] = None) -> dict:
        device = (body or {}).get("device")
        await self.control.stop(device if isinstance(device, str) else None)
        return {"stopped": True}

    def _settings_payload(self) -> dict:
        from omnia_infer_client.schemas.admin.settings import ServerSettings

        idle = self.settings.get().idle
        return {"idle_timeout_minutes": idle.minutes,
               "default_idle_timeout_minutes": ServerSettings().idle.minutes,
               "device_idle_timeout_minutes": dict(idle.by_device)}

    @staticmethod
    def _model_state(state: dict) -> dict:
        replicas = state.get("replicas", [])
        return {"running": any(r.get("running") for r in replicas),
               "on_gpu": bool(state.get("on_gpu")), "in_flight": state.get("in_flight", 0)}
