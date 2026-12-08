"""``WorkerPool``: 1..N replicas of one model in one mode; dispatches to the least-loaded one.

A replica starts when a request needs it, on the seat :class:`~omnia_infer.inference.serving.
scheduling.placement.Placement` finds; every request arriving while it starts waits for that
one start, never placing it again. A second replica starts only when every one is saturated
(off by default: ``max_replicas = 1``).

While placement hands its device to a waiting load the pool DRAINS: what is in flight (or
already queued for a slot) finishes, a new request waits at the door, and once the replica is
unloaded the door opens and that request starts it again like any other cold one.

Holds: ``PendingRegistration``, ``WorkerPool``.
"""

from __future__ import annotations

import asyncio
import dataclasses
import math
import time
from typing import TYPE_CHECKING, Awaitable, Callable

from omnia_infer.core.process.loopback_port import LoopbackPort
from omnia_infer.inference.serving.metrics import RefMeter
from omnia_infer.inference.serving.replicas.request_queue import QueueFull, RequestQueue
from omnia_infer.inference.serving.replicas.worker import Worker

if TYPE_CHECKING:
    from pathlib import Path

    from omnia_infer.client.schemas.values import ModelRef
    from omnia_infer.devices import Device
    from omnia_infer.inference.engines.launch import WorkerLaunch
    from omnia_infer.inference.serving.scheduling.placement import Seat


@dataclasses.dataclass(frozen=True)
class PendingRegistration:
    """A built :class:`WorkerPool`, ready for :meth:`~omnia_infer.inference.serving.model_manager.
    ModelManager.register`: what a :class:`~omnia_infer.server.services.pool_factory.WorkerPoolFactory`
    (a catalog model's factory, or a hand config's) hands back, so the caller never has to know
    how either was built."""

    ref: "ModelRef"
    kind: str
    pool: "WorkerPool"
    probe_name: str
    #: Which engine this pool launches through (``EngineService.remove_env()``'s own check, D7: an
    #: env a live pool still needs must never be deleted, catalog-tracked or not).
    engine_name: str


class WorkerPool:
    #: Seconds a request may wait for its replica to load, door included.
    load_wait_seconds: float = 300.0

    def __init__(self, model_id: str, required_mib: int, logs_dir: "Path", *,
                launch_factory: Callable[[int, "Device", float], "WorkerLaunch"],
                max_concurrency: int = 1, max_replicas: int = 1,
                offloadable: bool = False) -> None:
        """``offloadable``: its engine can keep part of the weights in system RAM, so placement
        may seat it on a GPU a little too small for all of them."""
        self.model_id = model_id
        self.required_mib = required_mib
        self._logs_dir = logs_dir
        self._launch_factory = launch_factory
        self.max_concurrency = max_concurrency
        self.max_replicas = max_replicas
        self.offloadable = offloadable
        self._workers: list[Worker] = []
        self._queues: list[RequestQueue] = []
        self._listeners: list[Callable[[], None]] = []
        self._door = asyncio.Event()
        self._door.set()
        #: What its waits and its replicas' loads are recorded into (``ModelManager.register``
        #: sets its own before the first replica starts).
        self.meter = RefMeter.detached(model_id)

    @property
    def workers(self) -> list[Worker]:
        return list(self._workers)

    def in_flight(self) -> int:
        return sum(q.in_flight for q in self._queues)

    def waiting(self) -> int:
        """Requests waiting: for a slot, for a replica's start, or at the door while it
        drains."""
        return sum(q.waiting + q.awaiting_start + q.held for q in self._queues)

    def running(self) -> bool:
        return any(w.running for w in self._workers)

    def busy(self) -> int:
        """What keeps it from being unloaded to make room: requests in flight (a streamed reply
        until its last chunk), requests queued for a slot or waiting for its start, and a
        replica still starting. Requests held at a draining pool's door are not among them."""
        return (sum(q.in_flight + q.waiting + q.awaiting_start for q in self._queues)
                + sum(w.streams for w in self._workers)
                + sum(1 for w in self._workers if w.starting))

    def on_device_mib(self, worker: Worker) -> int:
        """What ``worker`` holds of its device: what its launch says it holds (vLLM's share of
        the card), else the need, less the share it offloads."""
        launch = worker.launch_spec
        if launch is not None and launch.device_mib:
            return launch.device_mib
        return math.ceil(self.required_mib * (1.0 - worker.offload))

    # --- the change signal and the door -----------------------------------------------------------
    def watch(self, listener: Callable[[], None]) -> None:
        """Call ``listener()`` whenever it may have become idle or unloaded (a request ended, a
        stream ended, a replica stopped): a load waiting for room looks again."""
        self._listeners.append(listener)

    def _changed(self) -> None:
        for listener in self._listeners:
            listener()

    @property
    def draining(self) -> bool:
        return not self._door.is_set()

    def drain(self) -> None:
        """Hold every new request at the door: what is in flight or queued finishes, nothing
        new starts on it (it is about to give its device to a waiting load)."""
        self._door.clear()

    def undrain(self) -> None:
        """Open the door again: the requests held there go on (starting it again if it was
        unloaded meanwhile)."""
        self._door.set()

    # --- traffic ---------------------------------------------------------------------------------
    def _new_replica(self) -> tuple[Worker, RequestQueue]:
        port = LoopbackPort.any_free()
        worker = Worker(self.model_id, self._launch_factory, port, self._logs_dir,
                        meter=self.meter)
        worker.on_release = self._changed
        queue = RequestQueue(max_concurrency=self.max_concurrency)
        self._workers.append(worker)
        self._queues.append(queue)
        return worker, queue

    async def pick(self, place: Callable[[], Awaitable["Seat"]]) -> tuple[Worker, RequestQueue]:
        """The replica a request should use, waiting (within :attr:`load_wait_seconds`) for it
        to start if it is not running: the first request to find it stopped begins the start,
        every later one waits for that same start.

        ``place`` is asked only when a replica is to START: a running one keeps its device
        whatever has happened on it since (another user starting there included).

        Raises:
            QueueFull: the waiting room is full.
            LoadTimeout: it did not start within :attr:`load_wait_seconds`.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.load_wait_seconds
        if self.draining and self._queues:
            began = time.perf_counter()
            await self._queues[0].wait_for_start(self._door.wait(), self.load_wait_seconds,
                                                 held=True)
            self.meter.waited("door", time.perf_counter() - began)
        for worker, queue in zip(self._workers, self._queues, strict=True):
            if not worker.running or worker.starting:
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
        if worker.running and not worker.starting:
            return worker, queue
        if not worker.starting:
            worker.begin(place, self.load_wait_seconds)
        began = time.perf_counter()
        await queue.wait_for_start(worker.started(), deadline - loop.time())
        self.meter.waited("load", time.perf_counter() - began)
        return worker, queue

    async def forward(self, place: Callable[[], Awaitable["Seat"]], method: str, path: str,
                      body: bytes, headers: dict) -> tuple:
        """One request: admitted through the replica's queue, forwarded, or ``QueueFull``.

        Returns ``(response, worker)`` — the caller tells ``worker`` once a streamed reply
        ends (:class:`~omnia_infer.server.api.routes.openai.stream_relay.StreamRelay`), so it
        counts in flight, and the idle clock restarts, only when the stream really finished.
        """
        try:
            worker, queue = await self.pick(place)
            began = time.perf_counter()
            async with queue.admit():
                self.meter.waited("slot", time.perf_counter() - began)
                response = await worker.send(method, path, body, headers)
            return response, worker
        finally:
            self._changed()

    def status(self) -> dict:
        return {"model": self.model_id, "replicas": [w.status() for w in self._workers],
               "in_flight": self.in_flight()}

    async def stop_all(self, reason: str) -> bool:
        stopped = any(w.running for w in self._workers)
        for worker in self._workers:
            await worker.unload(reason)
        self._changed()
        return stopped

    async def stop_if_idle(self, timeout_seconds: float) -> bool:
        """Unload each replica idle past ``timeout_seconds``; never one with a request still in
        flight, queued, or streaming."""
        if self.busy():
            return False
        stopped = False
        for worker in self._workers:
            if await worker.stop_if_idle(timeout_seconds):
                stopped = True
        if stopped:
            self._changed()
        return stopped


__all__ = ["PendingRegistration", "QueueFull", "WorkerPool"]
