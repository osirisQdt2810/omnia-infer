"""``ControlService``: ``GET /admin/status`` (every model and mode: where it runs, its offload),
``POST /admin/warm``/``/stop`` (per device), ``GET /admin/routes`` (the route table, D20,
as ``omnia.routing.v1`` writes it) and ``POST /admin/gateway/recycle`` (the gateway workers
replaced one at a time, 1.0).

Each replica's ``argv`` is shown to an admin token only: it holds the server's own paths (its
home, the engine's interpreter, the weights), which a token that may only use the server has no
need of. Any other token sees the field empty, as for a replica that does not run.
"""

from __future__ import annotations

import contextlib
import dataclasses
from typing import TYPE_CHECKING, Callable, Optional, Sequence

from omnia_infer.client.codec import Codec
from omnia_infer.client.schemas.admin.status import DeviceStatus, ServerStatus, WorkerStatus
from omnia_infer.core.contracts.admission.grant import Ask, Outcome
from omnia_infer.core.contracts.routing.routes import ROUTING_WIRE
from omnia_infer.core.errors import BadRequest, Busy, NotConfigured

if TYPE_CHECKING:
    from omnia_infer.coordinator.admin.jobs import JobBoard
    from omnia_infer.coordinator.model_manager import ModelManager
    from omnia_infer.coordinator.models.installed import InstalledModels
    from omnia_infer.core.contracts.routing.source import RouteTableSource

#: What ``stop``'s own ``device`` means (``ModelManager.stop_all``'s own rule): every model on
#: the CPU, or every model on the GPU — never a probe's own backend name.
_DEVICES = frozenset({"cpu", "gpu"})


class ControlService:
    def __init__(self, model_manager: "ModelManager", installed_models: "InstalledModels",
                job_board: "JobBoard", version: str, model_filter_raw: str = "", *,
                routes: Optional["RouteTableSource"] = None) -> None:
        """``routes``: the route table (None: the manager's own)."""
        self.model_manager = model_manager
        self._routes = routes
        self.installed_models = installed_models
        self.job_board = job_board
        self.version = version
        self.model_filter_raw = model_filter_raw
        #: Begins a recycle of the gateway workers and answers how many there are (raising
        #: ``RuntimeError`` while one runs); None with one process (``[gateway] workers = 1``).
        self.recycler: Optional[Callable[[], int]] = None

    def status(self, *, admin: bool = False) -> ServerStatus:
        """Every model and mode; ``admin`` False (a ``use`` token): each replica's ``argv``
        empty."""
        # The tolerant decode: a row's (and a replica's) keys beyond the contract are dropped.
        workers = tuple(Codec.decode(WorkerStatus, row) for row in self.model_manager.status())
        if not admin:
            workers = tuple(dataclasses.replace(w, replicas=tuple(
                dataclasses.replace(r, argv=()) for r in w.replicas)) for w in workers)
        devices: tuple[DeviceStatus, ...] = ()
        running = [job for job in self.job_board.list() if job.state == "running"]
        return ServerStatus(version=self.version, workers=workers, devices=devices,
                            gpu={}, jobs_running=len(running),
                            model_filter=self.model_filter_raw,
                            warnings=tuple(self.installed_models.context_warnings()))

    async def warm(self, model_ids: Sequence[str]) -> list[str]:
        """Load each of ``model_ids`` now, in the mode a request naming it would run in."""
        for model_id in model_ids:
            # A failed warm-up is reported in /status, not raised to the caller.
            with contextlib.suppress(Exception):
                ref = self.installed_models.resolve("", model_id)
                self.installed_models.ensure(ref)
                (await self.model_manager.admission.admit(Ask(ref))).settle(Outcome.DONE)
        return list(model_ids)

    async def stop(self, device: Optional[str] = None) -> list[str]:
        """Raises :class:`~omnia_infer.core.errors.BadRequest` for a ``device`` that is
        not ``cpu``/``gpu``/unset."""
        if device is not None and device not in _DEVICES:
            raise BadRequest(f"device must be \"cpu\" or \"gpu\", not {device!r}")
        return await self.model_manager.stop_all("asked to stop", device=device)

    def routes(self) -> dict:
        """The route table now, as proto3 JSON (``omnia.routing.v1.RouteTableSnapshot``)."""
        source = self._routes if self._routes is not None else self.model_manager.routes
        return ROUTING_WIRE.encode(source.current())

    def recycle(self) -> int:
        """Begin replacing every gateway worker, one at a time; how many there are.

        Raises:
            NotConfigured: one process serves (``[gateway] workers = 1``): nothing to recycle.
            Busy: shutting down, or a recycle still runs.
        """
        if self.recycler is None:
            raise NotConfigured("one process serves ([gateway] workers = 1): there are no "
                                "gateway workers to recycle")
        try:
            return self.recycler()
        except RuntimeError as exc:
            raise Busy("the gateway workers are being recycled or stopped; try again once "
                       "they are done") from exc
