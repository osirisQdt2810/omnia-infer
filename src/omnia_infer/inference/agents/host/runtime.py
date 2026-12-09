"""``AgentRuntime``: an agent process's life on the agent protocol (§5.2): register with a
snapshot, report on one ordered stream (queued events, then a snapshot taken after them) every
heartbeat and at once when an event is queued, long-poll for commands and carry them out on its
``NodeAgent``; register again when told to; unload everything and stop when told to, or when the
coordinator has been out of reach for ``orphan_leases`` leases.

No call waits longer than a lease beyond what it is asked to wait (a long-poll's own wait): an
answer later than that is useless, and a cut-off link is noticed, and healed, within a lease."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import time
from typing import TYPE_CHECKING, Callable, ClassVar, Optional

from omnia_infer.devices.probe import DeviceError, DevicesInUse, EligibilityCode
from omnia_infer.inference.agents.host.link import LinkDown, LinkRefused
from omnia_infer.inference.agents.messages import LoadOrder, ReplicaLoad, SliceReport
from omnia_infer.inference.agents.node import UnknownReplica
from omnia_infer.inference.agents.protocol import (
    AGENT_WIRE,
    AgentEvent,
    Command,
    CommandPoll,
    EventKind,
    Lease,
    ReasonCode,
    Registration,
    Report,
    Snapshot,
)
from omnia_infer.inference.agents.wire import WireError
from omnia_infer.inference.engines.launch import InsufficientMemory

if TYPE_CHECKING:
    from omnia_infer.inference.agents.host.book import ReplicaBook
    from omnia_infer.inference.agents.host.link import CoordinatorLink
    from omnia_infer.inference.agents.node import NodeAgent
    from omnia_infer.inference.engines.launch import WorkerLaunch

_LOG = logging.getLogger(__name__)

#: ``run()``'s exit codes: stopped (or orphaned) after unloading everything; refused.
STOPPED, REFUSED = 0, 2


class AgentRuntime:
    """One agent process on the protocol. Its ``agent`` supervises the processes ``book``
    holds; ``link`` reaches the coordinator."""

    #: Leases without any answer from the coordinator before it unloads everything and stops.
    orphan_leases: ClassVar[int] = 3
    #: The lease assumed before the first registration.
    first_lease_seconds: ClassVar[float] = 5.0
    #: The pause after a call that found the coordinator out of reach.
    retry_seconds: ClassVar[float] = 0.5
    #: A failed start's exception -> its reason code (a table; anything else: START_FAILED).
    REASONS: ClassVar[tuple[tuple[type[BaseException], ReasonCode], ...]] = (
        (InsufficientMemory, ReasonCode.INSUFFICIENT_MEMORY),
        (DevicesInUse, ReasonCode.IN_USE_BY_ANOTHER_USER),
        (UnknownReplica, ReasonCode.UNKNOWN_REPLICA),
    )

    def __init__(self, agent: "NodeAgent", book: "ReplicaBook", link: "CoordinatorLink", *,
                 agent_id: str, version: str,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._agent = agent
        self._book = book
        self._link = link
        self.agent_id = agent_id
        self._version = version
        self._clock = clock
        self._lease = Lease(0, self.first_lease_seconds, 1.0, 2.0)
        #: The highest command id carried out in this epoch.
        self._acked = 0
        self._events: list[AgentEvent] = []
        self._send_now = asyncio.Event()
        self._slices: tuple[SliceReport, ...] = ()
        self._loads: tuple[ReplicaLoad, ...] = ()
        self._last_contact = clock()
        self._stop = asyncio.Event()
        self._reregister = asyncio.Event()
        self.orphaned = False
        #: Each place under way, by replica id: an unload of it cancels it first.
        self._starting: dict[str, asyncio.Task] = {}
        self._tasks: set[asyncio.Task] = set()
        #: What each command kind does when it arrives (a table, not an if-chain).
        self._handlers: dict[str, Callable[[Command], None]] = {
            "place": self._accept_place, "unload": self._accept_unload}

    # --- life ----------------------------------------------------------------------------------
    async def run(self) -> int:
        """Until stopped, orphaned or refused; every replica is unloaded before it returns.
        The exit code: 0 stopped or orphaned, 2 refused (a wrong secret, an unknown version)."""
        self._last_contact = self._clock()
        try:
            await self._refresh()
            while not self._stop.is_set() and not self.orphaned:
                lease = await self._register()
                if lease is None:
                    break
                await self._serve(lease)
            return STOPPED
        except LinkRefused as exc:
            _LOG.error("the coordinator refused this agent: %s", exc)
            return REFUSED
        finally:
            await self._unload_all("the agent is stopping")
            await self._link.aclose()

    def stop(self) -> None:
        """Unload everything and stop (SIGTERM, CTRL_BREAK)."""
        self._stop.set()

    def _cut_off(self) -> bool:
        """Whether the coordinator has been out of reach for ``orphan_leases`` leases: then it
        is gone (killed without its job closing, on POSIX), and this agent stops."""
        silent = self._clock() - self._last_contact
        if silent > self.orphan_leases * self._lease.lease_seconds:
            if not self.orphaned:
                _LOG.warning("no answer from the coordinator for %.1fs; unloading everything",
                             silent)
            self.orphaned = True
        return self.orphaned

    def _contact(self) -> None:
        self._last_contact = self._clock()

    async def _register(self) -> Optional[Lease]:
        """Register with a fresh snapshot, retrying while the coordinator is out of reach; None
        once stopped or orphaned."""
        while not self._stop.is_set():
            if self._cut_off():
                return None
            try:
                lease = await self._link.register(Registration(
                    self.agent_id, self._version, os.getpid(), self._snapshot()),
                    timeout=self._lease.lease_seconds)
            except LinkDown as exc:
                _LOG.info("registering: %s", exc)
                await self._pause(self.retry_seconds)
                continue
            self._contact()
            self._lease, self._acked = lease, 0
            self._events.clear()
            _LOG.info("registered as %s (epoch %d)", self.agent_id, lease.epoch)
            return lease
        return None

    async def _serve(self, lease: Lease) -> None:
        """Report, poll and refresh until told to register again, stopped or orphaned."""
        self._reregister.clear()
        workers = [asyncio.ensure_future(self._sending(lease)),
                   asyncio.ensure_future(self._polling(lease)),
                   asyncio.ensure_future(self._refreshing(lease))]
        signals = [asyncio.ensure_future(self._stop.wait()),
                   asyncio.ensure_future(self._reregister.wait())]
        try:
            done, _pending = await asyncio.wait(workers + signals,
                                                return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                if task in workers and not task.cancelled() and task.exception() is not None:
                    raise task.exception()
        finally:
            for task in workers + signals:
                task.cancel()
            await asyncio.gather(*workers, *signals, return_exceptions=True)

    async def _pause(self, seconds: float) -> None:
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self._stop.wait(), seconds)

    # --- the ordered stream --------------------------------------------------------------------
    def _emit(self, kind: EventKind, replica_id: str, generation: int, **fields) -> None:
        self._events.append(AgentEvent(kind, replica_id, generation, **fields))
        self._send_now.set()

    def _snapshot(self) -> Snapshot:
        """The agent's state now: its devices and engine loads as last read, its replicas live."""
        return Snapshot(self._slices, self._agent.replicas(), self._loads)

    async def _sending(self, lease: Lease) -> None:
        while True:
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._send_now.wait(), lease.heartbeat_seconds)
            self._send_now.clear()
            events, self._events = self._events, []
            report = Report(self.agent_id, lease.epoch, tuple(events), self._snapshot())
            try:
                beat = await self._link.report(report, timeout=lease.lease_seconds)
            except LinkDown as exc:
                self._events = events + self._events  # sent again first, in order
                _LOG.info("reporting: %s", exc)
                if self._cut_off():
                    return
                continue
            self._contact()
            if beat.reregister:
                _LOG.info("the coordinator no longer holds epoch %d; registering again",
                          lease.epoch)
                self._reregister.set()
                return

    async def _polling(self, lease: Lease) -> None:
        while True:
            try:
                batch = await self._link.commands(
                    CommandPoll(self.agent_id, lease.epoch, self._acked), lease.poll_seconds,
                    timeout=lease.lease_seconds)
            except LinkDown as exc:
                _LOG.info("polling: %s", exc)
                if self._cut_off():
                    return
                await self._pause(self.retry_seconds)
                continue
            self._contact()
            if batch.reregister:
                self._reregister.set()
                return
            for command in batch.commands:
                if command.command_id <= self._acked:
                    continue  # at least once: already carried out
                self._acked = command.command_id
                handler = self._handlers.get(command.kind)
                if handler is None:
                    _LOG.info("command %d is of a kind this agent does not know; skipped",
                              command.command_id)
                    continue
                handler(command)

    async def _refreshing(self, lease: Lease) -> None:
        """Read the devices and the engines' loads once a heartbeat, so a report never waits
        on a probe or an engine."""
        while True:
            await asyncio.sleep(lease.heartbeat_seconds)
            await self._refresh()

    async def _refresh(self) -> None:
        try:
            self._slices = await asyncio.to_thread(self._inventory)
        except DeviceError as exc:
            _LOG.warning("the devices could not be read: %s", exc)
        try:
            self._loads = (await self._agent.engine_load()).replicas
        except Exception as exc:  # noqa: BLE001 - a load figure is never worth a report
            _LOG.info("the engines' load could not be read: %s", exc)

    def _inventory(self) -> tuple[SliceReport, ...]:
        """Every slice of the agent, read now (blocking: a probe runs ``nvidia-smi``)."""
        return tuple(self._agent.inventory(name) for name in self._agent.slices())

    # --- commands ------------------------------------------------------------------------------
    def _run(self, work) -> asyncio.Task:
        task = asyncio.ensure_future(work)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    def _accept_place(self, command: Command) -> None:
        order, launch = command.place.order, command.place.launch
        if order is None or launch is None:
            _LOG.warning("command %d places nothing; skipped", command.command_id)
            return
        try:
            AGENT_WIRE.validate(launch)
        except WireError as exc:
            self._emit(EventKind.FAILED, order.replica_id, order.generation,
                       reason_code=ReasonCode.INVALID_LAUNCH, detail=str(exc))
            return
        previous = self._book.process(order.replica_id)
        if not self._book.adopt(order, launch):
            return  # this generation is already placed: place is idempotent
        self._starting[order.replica_id] = self._run(self._place(order, launch, previous))

    async def _place(self, order: LoadOrder, launch: "WorkerLaunch", previous) -> None:
        try:
            if previous is not None and previous.running:
                await previous.unload("replaced by a newer generation")
            refusal = await self._recheck(order, launch)
            if refusal is not None:
                self._emit(EventKind.FAILED, order.replica_id, order.generation,
                           reason_code=refusal[0], detail=refusal[1])
                return
            process = self._book.process(order.replica_id)
            await self._agent.load(order, launched=lambda: self._emit(
                EventKind.SPAWNED, order.replica_id, order.generation, pid=process.pid))
        except asyncio.CancelledError:
            self._emit(EventKind.FAILED, order.replica_id, order.generation,
                       reason_code=ReasonCode.START_FAILED,
                       detail=f"{order.replica_id} was stopped while starting")
            return
        except Exception as exc:  # noqa: BLE001 - every failure is reported, coded
            self._emit(EventKind.FAILED, order.replica_id, order.generation,
                       reason_code=self._reason(exc), detail=str(exc))
            return
        finally:
            if self._starting.get(order.replica_id) is asyncio.current_task():
                del self._starting[order.replica_id]
        self._emit(EventKind.READY, order.replica_id, order.generation)

    def _reason(self, exc: BaseException) -> ReasonCode:
        return next((code for kind, code in self.REASONS if isinstance(exc, kind)),
                    ReasonCode.START_FAILED)

    async def _recheck(self, order: LoadOrder,
                       launch: "WorkerLaunch") -> Optional[tuple[ReasonCode, str]]:
        """The agent's own look before it starts anything (D4): the device is one of its own,
        a new model may start there, and the memory the launch holds is free. None: go."""
        try:
            self._slices = await asyncio.to_thread(self._inventory)
        except DeviceError as exc:
            return ReasonCode.START_FAILED, f"the devices could not be read: {exc}"
        wanted = order.device.id
        report = next((d for s in self._slices for d in s.devices if d.device.id == wanted),
                      None)
        if report is None:
            return ReasonCode.START_FAILED, f"{wanted} is not a device of agent {self.agent_id}"
        if not report.eligibility.eligible:
            code = (ReasonCode.IN_USE_BY_ANOTHER_USER
                    if report.eligibility.code is EligibilityCode.FOREIGN
                    else ReasonCode.START_FAILED)
            return code, f"{wanted}: {report.eligibility.reason}"
        if launch.device_mib and not report.device.has_room(launch.device_mib):
            model = order.model or "the model"
            return (ReasonCode.INSUFFICIENT_MEMORY,
                    f"{wanted} has {report.device.free_mib} MiB free; {model} holds "
                    f"{launch.device_mib} MiB")
        return None

    def _accept_unload(self, command: Command) -> None:
        self._run(self._unload(command.unload.replica_id, command.unload.generation,
                               command.unload.reason))

    async def _unload(self, replica_id: str, generation: int, reason: str) -> None:
        """Stop run ``generation`` of ``replica_id`` (cancelling its start if it is under way),
        then say ``STOPPED``; for a run it does not hold, only say it."""
        if self._book.generation(replica_id) == generation:
            starting = self._starting.get(replica_id)
            if starting is not None:
                starting.cancel()
                await asyncio.wait({starting})
            await self._agent.unload(replica_id, reason or "unloaded by the coordinator")
        self._emit(EventKind.STOPPED, replica_id, generation)

    async def _unload_all(self, reason: str) -> None:
        for task in list(self._tasks):
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        await asyncio.gather(*(self._agent.unload(p.replica_id, reason)
                               for p in self._book.processes()), return_exceptions=True)
