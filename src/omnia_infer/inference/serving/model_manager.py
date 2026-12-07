"""``ModelManager``: every model this gateway serves right now — building replicas, routing a
request to the right one, sharing devices between them.

Holds: ``ModelNotServed``, ``ModelManager``.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Mapping, Optional

from omnia_infer.inference.serving.scheduling.placement import Placement, Resident

if TYPE_CHECKING:
    from omnia_infer.devices import Device, DeviceProbe
    from omnia_infer.inference.serving.replicas.pool import WorkerPool


class ModelNotServed(LookupError):
    """A request named a model this server does not serve as a model of its kind."""

    def __init__(self, kind: str, requested: str, served: list[str]) -> None:
        self.kind = kind
        self.requested = requested
        self.served = list(served)
        super().__init__(f"this server does not serve {requested!r} as a {kind} model; it "
                         f"serves {', '.join(repr(s) for s in served)}")


class _Entry:
    __slots__ = ("model_id", "kind", "pool", "probe_name", "on_gpu", "engine_name")

    def __init__(self, model_id: str, kind: str, pool: "WorkerPool", probe_name: str,
                on_gpu: bool, engine_name: str) -> None:
        self.model_id = model_id
        self.kind = kind
        self.pool = pool
        self.probe_name = probe_name
        self.on_gpu = on_gpu
        self.engine_name = engine_name


class ModelManager:
    def __init__(self, probes: Mapping[str, "DeviceProbe"], *, single_device: bool = False,
                exclusive: bool = False, user_exclusive: bool = True) -> None:
        """``exclusive`` waives the busy signals (a probe's own ``exclusive``);
        ``user_exclusive`` is ``[devices] exclusive``: no new model on another user's GPU."""
        self.probes = dict(probes)
        for probe in self.probes.values():
            probe.exclusive = exclusive
            probe.user_exclusive = user_exclusive
        self._placements = {name: Placement(probe, single_device=single_device)
                           for name, probe in self.probes.items()}
        self._entries: dict[str, _Entry] = {}

    def register(self, model_id: str, kind: str, pool: "WorkerPool", probe_name: str,
                on_gpu: bool, engine_name: str) -> None:
        self.probes.setdefault(probe_name, self.probes.get(probe_name))
        self._entries[model_id] = _Entry(model_id, kind, pool, probe_name, on_gpu, engine_name)

    def unregister(self, model_id: str) -> Optional["WorkerPool"]:
        entry = self._entries.pop(model_id, None)
        return entry.pool if entry is not None else None

    def model_ids_of(self, kind: str) -> list[str]:
        return [e.model_id for e in self._entries.values() if e.kind == kind]

    def engines_in_use(self) -> frozenset[str]:
        """Every engine a live pool uses right now — catalog-tracked or a hand config alike
        (``EngineService.prune()``'s own check, so it never deletes an env a running worker
        still needs, prepared-library bookkeeping or not)."""
        return frozenset(e.engine_name for e in self._entries.values())

    # --- routing -----------------------------------------------------------------------------
    def route(self, kind: str, requested: str = "") -> Optional[str]:
        """The model id for ``kind`` that serves ``requested``; the first of that kind with no
        request name. None when nothing of ``kind`` is served.

        Raises:
            ModelNotServed: ``requested`` is not a model of ``kind`` this server serves.
        """
        of_kind = [e for e in self._entries.values() if e.kind == kind]
        if not of_kind:
            return None
        if not requested:
            return of_kind[0].model_id
        entry = next((e for e in of_kind if e.model_id == requested), None)
        if entry is None:
            raise ModelNotServed(kind, requested, [e.model_id for e in of_kind])
        return entry.model_id

    def listing(self) -> list[dict]:
        return [{"id": e.model_id, "object": "model", "owned_by": "omnia-infer", "kind": e.kind,
                "mode": "gpu" if e.on_gpu else "cpu", "on_gpu": e.on_gpu}
               for e in self._entries.values()]

    # --- traffic -----------------------------------------------------------------------------
    async def forward(self, model_id: str, method: str, path: str, body: bytes, headers: dict):
        entry = self._entries[model_id]
        placement = self._placements[entry.probe_name]

        async def place() -> "Device":
            # Asked only when a replica starts, so a running one is never refused for its card.
            return await placement.place(entry.pool.required_mib, self._residents(entry),
                                         computes=entry.on_gpu)

        return await entry.pool.forward(place, method, path, body, headers)

    def _residents(self, exclude: _Entry) -> list[Resident]:
        return [Resident(e.model_id, e.pool.workers[0], e.pool.required_mib,
                         e.pool.in_flight)
               for e in self._entries.values()
               if e is not exclude and e.probe_name == exclude.probe_name and e.pool.workers]

    # --- lifecycle / status --------------------------------------------------------------------
    def status(self) -> dict:
        out = {}
        for entry in self._entries.values():
            state = entry.pool.status()
            state["on_gpu"] = entry.on_gpu
            out[entry.model_id] = state
        return out

    def on_gpu(self) -> dict[str, bool]:
        return {model_id: entry.on_gpu for model_id, entry in self._entries.items()}

    def pools(self) -> list[tuple["WorkerPool", bool]]:
        return [(e.pool, e.on_gpu) for e in self._entries.values()]

    async def stop_all(self, reason: str, *, device: Optional[str] = None) -> list[str]:
        entries = [e for e in self._entries.values() if self._on(e, device)]
        results = await asyncio.gather(*(e.pool.stop_all(reason) for e in entries),
                                       return_exceptions=True)
        stopped = []
        for entry, result in zip(entries, results, strict=True):
            if isinstance(result, BaseException):
                print(f"[{entry.model_id}] stop failed: {result!r}", flush=True)
            elif result:
                stopped.append(entry.model_id)
        return stopped

    @staticmethod
    def _on(entry: _Entry, device: Optional[str]) -> bool:
        return device is None or entry.on_gpu == (device == "gpu")

    async def shutdown(self, reason: str = "gateway shutting down") -> None:
        await self.stop_all(reason)
