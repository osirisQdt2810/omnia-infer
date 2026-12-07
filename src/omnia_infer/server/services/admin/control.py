"""``ControlService``: ``GET /admin/status``, ``POST /admin/warm``/``/stop`` (per device)."""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Optional, Sequence

from omnia_infer_client.schemas.admin.status import DeviceStatus, ServerStatus, WorkerStatus

from omnia_infer.core.errors import BadRequest

if TYPE_CHECKING:
    from omnia_infer.inference.serving import ModelManager
    from omnia_infer.server.services.jobs import JobBoard

#: What ``stop``'s own ``device`` means (``ModelManager.stop_all``'s own rule): every model on
#: the CPU, or every model on the GPU — never a probe's own backend name.
_DEVICES = frozenset({"cpu", "gpu"})


class ControlService:
    def __init__(self, model_manager: "ModelManager", job_board: "JobBoard", version: str,
                model_filter_raw: str = "") -> None:
        self.model_manager = model_manager
        self.job_board = job_board
        self.version = version
        self.model_filter_raw = model_filter_raw

    def status(self) -> ServerStatus:
        state = self.model_manager.status()
        workers = tuple(WorkerStatus(model=model_id, kind="", running=s.get("running", False),
                                     device=None, idle_seconds=s.get("replicas", [{}])[0]
                                     .get("idle_seconds", 0.0) if s.get("replicas") else 0.0,
                                     in_flight=s.get("in_flight", 0))
                       for model_id, s in state.items())
        devices: tuple[DeviceStatus, ...] = ()
        running = [job for job in self.job_board.list() if job.state == "running"]
        return ServerStatus(version=self.version, workers=workers, devices=devices,
                            gpu={}, jobs_running=len(running),
                            model_filter=self.model_filter_raw)

    async def warm(self, model_ids: Sequence[str]) -> list[str]:
        for model_id in model_ids:
            # A failed warm-up is reported in /status, not raised to the caller.
            with contextlib.suppress(Exception):
                await self.model_manager.forward(model_id, "GET", "/health", b"", {})
        return list(model_ids)

    async def stop(self, device: Optional[str] = None) -> list[str]:
        """Raises :class:`~omnia_infer.server.services.failures.BadRequest` for a ``device`` that is
        not ``cpu``/``gpu``/unset."""
        if device is not None and device not in _DEVICES:
            raise BadRequest(f"device must be \"cpu\" or \"gpu\", not {device!r}")
        return await self.model_manager.stop_all("asked to stop", device=device)
