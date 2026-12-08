"""``WorkerPool``: 1..N replicas of one served model; dispatches to the least-loaded one.

A second replica starts only when every one is saturated AND :class:`~omnia_infer.inference.serving.
placement.Placement` finds a device with room. Off by default (``max_replicas = 1``), so 0.6
behaves exactly like 0.5 and the mechanism already exists for later (§4).

Holds: ``PendingRegistration``, ``WorkerPool``.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Awaitable, Callable

from omnia_infer.core.process.loopback_port import LoopbackPort
from omnia_infer.inference.serving.replicas.request_queue import QueueFull, RequestQueue
from omnia_infer.inference.serving.replicas.worker import Worker

if TYPE_CHECKING:
    from pathlib import Path

    from omnia_infer.devices import Device
    from omnia_infer.inference.engines.launch import WorkerLaunch


@dataclasses.dataclass(frozen=True)
class PendingRegistration:
    """A built :class:`WorkerPool`, ready for :meth:`~omnia_infer.inference.serving.model_manager.
    ModelManager.register`: what a :class:`~omnia_infer.server.services.pool_factory.WorkerPoolFactory`
    (a catalog pick's factory, or a hand config's) hands back, so the caller never has to know
    how either was built."""

    model_id: str
    kind: str
    pool: "WorkerPool"
    probe_name: str
    on_gpu: bool
    #: Which engine this pool launches through (``EngineService.remove_env()``'s own check, D7: an
    #: env a live pool still needs must never be deleted, catalog-tracked or not).
    engine_name: str


class WorkerPool:
    def __init__(self, model_id: str, required_mib: int, logs_dir: "Path", *,
                launch_factory: Callable[[int, "Device"], "WorkerLaunch"],
                max_concurrency: int = 1, max_replicas: int = 1) -> None:
        self.model_id = model_id
        self.required_mib = required_mib
        self._logs_dir = logs_dir
        self._launch_factory = launch_factory
        self.max_concurrency = max_concurrency
        self.max_replicas = max_replicas
        self._workers: list[Worker] = []
        self._queues: list[RequestQueue] = []

    @property
    def workers(self) -> list[Worker]:
        return list(self._workers)

    def in_flight(self) -> int:
        return sum(q.in_flight for q in self._queues)

    def running(self) -> bool:
        return any(w.running for w in self._workers)

    def _new_replica(self) -> tuple[Worker, RequestQueue]:
        port = LoopbackPort.any_free()
        worker = Worker(self.model_id, self._launch_factory, port, self._logs_dir)
        queue = RequestQueue(max_concurrency=self.max_concurrency)
        self._workers.append(worker)
        self._queues.append(queue)
        return worker, queue

    async def pick(self, place: Callable[[], Awaitable["Device"]]) -> tuple[Worker, RequestQueue]:
        """The replica a request should use, starting one on the device ``place()`` chooses if
        none exists yet, or if every existing one is saturated and a new replica is allowed.

        ``place`` is asked only when a replica is to START: a running one keeps its device
        whatever has happened on it since (another user starting there included)."""
        for worker, queue in zip(self._workers, self._queues, strict=True):
            if not worker.running:
                continue
            if queue.in_flight + queue.waiting < self.max_concurrency:
                return worker, queue
        if len(self._workers) < self.max_replicas or not self._workers:
            worker, queue = self._new_replica()
        else:
            # Every replica saturated, and no more allowed: the least-loaded one still queues it
            # (RequestQueue's own bounded waiting room answers queue_full once that is full too).
            worker, queue = min(zip(self._workers, self._queues, strict=True),
                                key=lambda pair: pair[1].in_flight + pair[1].waiting)
        if not worker.running:
            await worker.load(await place())
        return worker, queue

    async def forward(self, place: Callable[[], Awaitable["Device"]], method: str, path: str,
                      body: bytes, headers: dict) -> tuple:
        """One request: admitted through the replica's queue, forwarded, or ``QueueFull``.

        Returns ``(response, worker)`` — the caller touches ``worker`` once a streamed reply
        ends (:class:`~omnia_infer.server.api.routes.openai.stream_relay.StreamRelay`), so the idle clock reflects
        when the stream really finished, not when its headers arrived.
        """
        worker, queue = await self.pick(place)
        async with queue.admit():
            response = await worker.send(method, path, body, headers)
        return response, worker

    def status(self) -> dict:
        return {"model": self.model_id, "replicas": [w.status() for w in self._workers],
               "in_flight": self.in_flight()}

    async def stop_all(self, reason: str) -> bool:
        stopped = any(w.running for w in self._workers)
        for worker in self._workers:
            await worker.unload(reason)
        return stopped

    async def stop_if_idle(self, timeout_seconds: float) -> bool:
        stopped = False
        for worker in self._workers:
            if await worker.stop_if_idle(timeout_seconds):
                stopped = True
        return stopped


__all__ = ["QueueFull", "WorkerPool"]
