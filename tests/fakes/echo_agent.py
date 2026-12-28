"""``EchoAgent``: an agent process played in memory against an ``AgentDirectory``: it registers
with a snapshot of its devices, long-polls its commands, and answers each as a well-behaved
agent would, in one report with its snapshot: a ``place`` with ``SPAWNED`` then ``READY`` (or the
failure a test scripts), an ``unload`` with ``STOPPED``. A test may hold a start at ``SPAWNED``."""

from __future__ import annotations

import asyncio
import contextlib
import itertools
from typing import Optional, Sequence

from omnia_infer.coordinator.agents import AgentDirectory
from omnia_infer.core.contracts.agent.messages import (
    DeviceReport,
    ReplicaReport,
    ReplicaState,
    SliceReport,
)
from omnia_infer.core.contracts.agent.protocol import (
    AgentEvent,
    CommandPoll,
    EventKind,
    ReasonCode,
    Registration,
    Report,
    Snapshot,
)
from omnia_infer.core.devices import Device


class EchoAgent:
    _pids = itertools.count(5000)

    def __init__(self, directory: AgentDirectory, devices: Sequence[Device], *,
                 agent_id: str = "echo", slice_name: str = "nvidia") -> None:
        self.directory = directory
        self.agent_id = agent_id
        self.slice_name = slice_name
        self.devices = list(devices)
        #: Replica id -> the reason code its next place fails with.
        self.fail: dict[str, ReasonCode] = {}
        #: Hold every start at SPAWNED while cleared.
        self.ready_gate = asyncio.Event()
        self.ready_gate.set()
        #: What runs: replica id -> its report.
        self.running: dict[str, ReplicaReport] = {}
        #: Every command it carried out, in order: ``(kind, replica id, generation)``.
        self.done: list[tuple[str, str, int]] = []
        self.epoch = 0
        self._acked = 0
        self._task: Optional[asyncio.Task] = None
        self._places: set[asyncio.Task] = set()

    def snapshot(self) -> Snapshot:
        devices = tuple(DeviceReport(d, d.eligibility(True)) for d in self.devices)
        return Snapshot((SliceReport(self.slice_name, devices),), tuple(self.running.values()))

    def register(self) -> None:
        self.epoch = self.directory.register(
            Registration(self.agent_id, "test", 1, self.snapshot())).epoch
        self._acked = 0

    def report(self, *events: AgentEvent) -> None:
        self.directory.report(Report(self.agent_id, self.epoch, events, self.snapshot()))

    async def __aenter__(self) -> EchoAgent:
        self.register()
        self._task = asyncio.ensure_future(self._serve())
        return self

    async def __aexit__(self, *_exc) -> None:
        self.ready_gate.set()
        for task in [self._task, *self._places]:
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

    async def _serve(self) -> None:
        while True:
            batch = await self.directory.commands(
                CommandPoll(self.agent_id, self.epoch, self._acked))
            if batch.reregister:
                return
            for command in batch.commands:
                if command.command_id <= self._acked:
                    continue
                self._acked = command.command_id
                if command.place is not None:
                    task = asyncio.ensure_future(self._place(command.place.order))
                    self._places.add(task)
                    task.add_done_callback(self._places.discard)
                elif command.unload is not None:
                    self._unload(command.unload.replica_id, command.unload.generation)

    async def _place(self, order) -> None:
        self.done.append(("place", order.replica_id, order.generation))
        code = self.fail.pop(order.replica_id, None)
        if code is not None:
            self.report(AgentEvent(EventKind.FAILED, order.replica_id, order.generation,
                                   reason_code=code, detail=f"scripted {code.value}"))
            return
        pid = next(self._pids)
        self.running[order.replica_id] = ReplicaReport(
            order.replica_id, order.model, ReplicaState.STARTING, order.device, order.offload,
            order.port, generation=order.generation, pid=pid)
        self.report(AgentEvent(EventKind.SPAWNED, order.replica_id, order.generation, pid=pid))
        await self.ready_gate.wait()
        if order.replica_id in self.running:
            self.running[order.replica_id] = ReplicaReport(
                order.replica_id, order.model, ReplicaState.READY, order.device,
                order.offload, order.port, generation=order.generation, pid=pid)
            self.report(AgentEvent(EventKind.READY, order.replica_id, order.generation))

    def _unload(self, replica_id: str, generation: int) -> None:
        self.done.append(("unload", replica_id, generation))
        self.running.pop(replica_id, None)
        self.report(AgentEvent(EventKind.STOPPED, replica_id, generation))
