"""``AgentRuntime``: an agent process's life on the agent protocol (§5.2): register with a
snapshot, report on one ordered stream (queued events, then a snapshot taken after them) every
heartbeat and at once when an event is queued, long-poll for commands and carry them out on its
``NodeAgent``; register again when told to; unload everything and stop when told to, or when the
coordinator has been out of reach for ``orphan_leases`` leases.

No call waits longer than a lease beyond what it is asked to wait (a long-poll's own wait): an
answer later than that is useless, and a cut-off link is noticed, and healed, within a lease.

A node agent (another machine's, ``remote``) never stops for a coordinator out of reach: nothing on
its host would start it again. It unloads everything and keeps registering, with a backoff. Its
registration says where its proxy is, what it runs on and what it holds installed; its lease
carries the data token its proxy takes. Its token may be read again (``token``): at each
registration and once after a refusal, so a rotated token needs no restart.

With ``drain_seconds`` (1.0, D37), being told to stop drains first: its snapshots say
``draining``, so the coordinator places nothing more on it and moves its replicas' traffic
elsewhere, unloading each once idle; it stops once it runs nothing, once the drain's deadline
passes (then it unloads what is left), or once the coordinator has been out of reach for a
lease. Told a second time, it stops at once. With none (``serve``'s own agents), it stops at
once."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import time
from typing import TYPE_CHECKING, Callable, ClassVar, Optional

from omnia_infer.core.wire import WireError
from omnia_infer.devices.probe import (
    DEVICE_PROBES,
    DeviceError,
    DevicesInUse,
    EligibilityCode,
)
from omnia_infer.inference.agents.host.link import LinkDown, LinkRefused
from omnia_infer.inference.agents.kv_relay import KvRelay
from omnia_infer.inference.agents.messages import LoadOrder, ReplicaLoad, SliceReport
from omnia_infer.inference.agents.node import PortTaken, UnknownReplica
from omnia_infer.inference.agents.protocol import (
    AGENT_WIRE,
    AgentEvent,
    Command,
    CommandPoll,
    EventKind,
    Installed,
    Lease,
    ReasonCode,
    Registration,
    Report,
    Snapshot,
)
from omnia_infer.inference.engines.launch import InsufficientMemory

if TYPE_CHECKING:
    from omnia_infer.inference.agents.host.book import ReplicaBook
    from omnia_infer.inference.agents.host.ledger import OrphanLedger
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
    #: The longest pause between a cut-off node agent's registrations (it doubles up to this).
    max_retry_seconds: ClassVar[float] = 10.0
    #: How often a drain looks whether it is over.
    drain_check_seconds: ClassVar[float] = 0.25
    #: A failed start's exception -> its reason code (a table; anything else: START_FAILED).
    REASONS: ClassVar[tuple[tuple[type[BaseException], ReasonCode], ...]] = (
        (InsufficientMemory, ReasonCode.INSUFFICIENT_MEMORY),
        (DevicesInUse, ReasonCode.IN_USE_BY_ANOTHER_USER),
        (UnknownReplica, ReasonCode.UNKNOWN_REPLICA),
        (PortTaken, ReasonCode.PORT_IN_USE),
    )

    def __init__(self, agent: "NodeAgent", book: "ReplicaBook", link: "CoordinatorLink", *,
                 agent_id: str, version: str, clock: Callable[[], float] = time.monotonic,
                 remote: bool = False, data_url: str = "", platform: str = "",
                 holdings: Optional[Callable[[], Installed]] = None,
                 token: Optional[Callable[[], str]] = None,
                 ledger: Optional["OrphanLedger"] = None, drain_seconds: float = 0.0) -> None:
        """``remote``: a node agent (another machine's), which never stops when cut off;
        ``data_url``, ``platform`` and ``holdings()`` (read off the loop) are what it registers
        with; ``token()`` reads its token again; ``ledger`` records its engines' groups;
        ``drain_seconds``: how long a stop may drain before it unloads what is left (0: it
        stops at once)."""
        self._agent = agent
        self._book = book
        self._link = link
        self.agent_id = agent_id
        self._version = version
        self._clock = clock
        self.remote = remote
        self._data_url = data_url
        self._platform = platform
        self._holdings = holdings
        self._installed = Installed()
        self._token = token
        self._secret = token() if token is not None else ""
        self._ledger = ledger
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
        self.drain_seconds = drain_seconds
        #: Told to stop, it drains (its snapshots say so) until it runs nothing.
        self.draining = False
        self._drain_task: Optional[asyncio.Task] = None
        #: Each place under way, by replica id: an unload of it cancels it first.
        self._starting: dict[str, asyncio.Task] = {}
        self._tasks: set[asyncio.Task] = set()
        #: What each command kind does when it arrives (a table, not an if-chain).
        self._handlers: dict[str, Callable[[Command], None]] = {
            "place": self._accept_place, "unload": self._accept_unload}

    @property
    def data_token(self) -> str:
        """The bearer this epoch's lease gave its proxy; "" before the first registration."""
        return self._lease.data_token

    # --- life ----------------------------------------------------------------------------------
    async def run(self) -> int:
        """Until stopped, orphaned (this host's agent) or refused; every replica is unloaded
        before it returns. The exit code: 0 stopped or orphaned, 2 refused (a wrong secret or
        token, an unknown version, a node the coordinator does not take)."""
        self._last_contact = self._clock()
        try:
            await self._refresh()
            while not self._stop.is_set() and not (self.orphaned and not self.remote):
                lease = await self._register()
                if lease is None:
                    break
                await self._serve(lease)
            return STOPPED
        except LinkRefused as exc:
            _LOG.error("the coordinator refused this agent: %s", exc)
            return REFUSED
        finally:
            if self._drain_task is not None:
                self._drain_task.cancel()
            await self._unload_all("the agent is stopping")
            await self._link.aclose()

    async def _call(self, call, *args, **kwargs):
        """``call`` on the link; refused, once more with the token read again if it changed
        (a rotation whose grace ended), so the session goes on: registering again would
        unload every replica. Changed since the call began counts too: the report and the
        poll may both be refused, and the first one reads the new token."""
        sent_with = self._secret
        try:
            return await call(*args, **kwargs)
        except LinkRefused as exc:
            if self._secret == sent_with and not self._token_changed():
                raise
            _LOG.info("refused (%s); calling again with the token read again", exc)
            return await call(*args, **kwargs)

    def _token_changed(self) -> bool:
        """Read the token again; whether it changed (and is sent from now on)."""
        if self._token is None:
            return False
        fresh = self._token()
        if not fresh or fresh == self._secret:
            return False
        self._secret = fresh
        self._link.authorise(fresh)
        return True

    def stop(self) -> None:
        """Told to stop (SIGTERM, CTRL_BREAK): drain first when it has ``drain_seconds``,
        else (or told again) unload everything and stop now."""
        if self.draining or self.drain_seconds <= 0:
            self._stop.set()
            return
        self.draining = True
        _LOG.info("draining: nothing new is placed here; stopping once no replica runs, or "
                  "in %.0fs", self.drain_seconds)
        self._send_now.set()
        # Not one of ``_tasks``: unloading everything (cut off) must not end the drain's watch.
        self._drain_task = asyncio.ensure_future(
            self._drain(self._clock() + self.drain_seconds))

    async def _drain(self, deadline: float) -> None:
        """Until no replica runs or starts, ``deadline`` passes, or the coordinator has not
        answered for a lease (nothing would move its replicas then); then stop."""
        while not self._stop.is_set():
            if not self._starting and not any(r.running for r in self._agent.replicas()):
                _LOG.info("drained: no replica runs here")
                break
            if self._clock() >= deadline:
                _LOG.warning("the drain's %.0fs are over: unloading what is left",
                             self.drain_seconds)
                break
            if self._clock() - self._last_contact > self._lease.lease_seconds:
                _LOG.warning("the coordinator is out of reach while draining: stopping now")
                break
            await self._pause(self.drain_check_seconds)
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
        once stopped or orphaned (a node agent, cut off, unloads everything and keeps trying,
        each pause twice the last, up to :attr:`max_retry_seconds`)."""
        pause = self.retry_seconds
        while not self._stop.is_set():
            if self._cut_off():
                if not self.remote:
                    return None
                await self._unload_all("the coordinator is out of reach")
                pause = min(pause * 2, self.max_retry_seconds)
            self._token_changed()
            try:
                lease = await self._call(self._link.register, Registration(
                    self.agent_id, self._version, os.getpid(), self._snapshot(),
                    self._data_url, self._platform), timeout=self._lease.lease_seconds)
            except LinkDown as exc:
                _LOG.info("registering: %s", exc)
                await self._pause(pause)
                continue
            self._contact()
            self.orphaned = False
            self._lease, self._acked = lease, 0
            self._events.clear()
            # A new epoch: the stopped runs' generations are done with (a coordinator started
            # again counts from 1); one still starting is left to its task. A run still going
            # is of the old epoch: a place of the new one replaces it, whatever its generation.
            self._book.renew()
            for process in self._book.processes():
                if not process.running and process.replica_id not in self._starting:
                    self._book.forget(process.replica_id)
            _LOG.info("registered as %s (epoch %d)", self.agent_id, lease.epoch)
            return lease
        return None

    async def _serve(self, lease: Lease) -> None:
        """Report, poll and refresh until told to register again, stopped or orphaned."""
        self._reregister.clear()
        workers = [asyncio.ensure_future(self._sending(lease)),
                   asyncio.ensure_future(self._polling(lease)),
                   asyncio.ensure_future(self._refreshing(lease)),
                   asyncio.ensure_future(self._relaying(lease))]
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

    async def _relaying(self, lease: Lease) -> None:
        """Relay its engines' KV events (``omnia.kv.v1``, D25) for this epoch: every stream
        starts with a reset, so a new registration rebuilds the coordinator's index."""
        runs = getattr(self._agent, "kv_runs", None)
        if runs is None:  # an agent with no engines of its own: nothing to relay, ever
            await asyncio.get_running_loop().create_future()
        relay = KvRelay(runs, lambda batch: self._call(self._link.publish_kv, batch,
                                                       timeout=lease.lease_seconds),
                        agent_id=self.agent_id, epoch=lambda: lease.epoch)
        await relay.run()

    async def _pause(self, seconds: float) -> None:
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self._stop.wait(), seconds)

    # --- the ordered stream --------------------------------------------------------------------
    def _emit(self, kind: EventKind, replica_id: str, generation: int, **fields) -> None:
        self._events.append(AgentEvent(kind, replica_id, generation, **fields))
        self._send_now.set()

    def _snapshot(self) -> Snapshot:
        """The agent's state now: its devices, engine loads and holdings as last read, its
        replicas live."""
        return Snapshot(self._slices, self._agent.replicas(), self._loads, self._installed,
                        self.draining)

    async def _sending(self, lease: Lease) -> None:
        while True:
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._send_now.wait(), lease.heartbeat_seconds)
            self._send_now.clear()
            events, self._events = self._events, []
            report = Report(self.agent_id, lease.epoch, tuple(events), self._snapshot())
            try:
                beat = await self._call(self._link.report, report,
                                        timeout=lease.lease_seconds)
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
                batch = await self._call(
                    self._link.commands, CommandPoll(self.agent_id, lease.epoch, self._acked),
                    lease.poll_seconds, timeout=lease.lease_seconds)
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
        if self._holdings is not None:
            try:
                self._installed = await asyncio.to_thread(self._holdings)
            except Exception as exc:  # noqa: BLE001 - kept as last read
                _LOG.warning("what is installed could not be read: %s", exc)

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
        if self.draining:
            self._emit(EventKind.FAILED, order.replica_id, order.generation,
                       reason_code=ReasonCode.START_FAILED,
                       detail=f"agent {self.agent_id} is draining")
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
        superseded = self._starting.get(order.replica_id)
        if superseded is not None:
            superseded.cancel()  # its order no longer stands: it must start nothing
        process = self._book.process(order.replica_id)
        self._starting[order.replica_id] = self._run(
            self._place(order, launch, previous, process))

    async def _place(self, order: LoadOrder, launch: "WorkerLaunch", previous,
                     process) -> None:
        """Start ``process``, the one ``order`` made, unless another order has replaced it in
        the book meanwhile (then this one starts nothing)."""
        try:
            if previous is not None and previous.running:
                await previous.unload("replaced by a newer generation")
            refusal = await self._recheck(order, launch)
            if refusal is not None:
                self._emit(EventKind.FAILED, order.replica_id, order.generation,
                           reason_code=refusal[0], detail=refusal[1])
                return
            if self._book.process(order.replica_id) is not process:
                raise asyncio.CancelledError  # replaced while it looked

            def spawned() -> None:
                if self._ledger is not None:
                    self._ledger.record(process.pid)
                self._emit(EventKind.SPAWNED, order.replica_id, order.generation,
                           pid=process.pid)

            await self._agent.load(order, launched=spawned)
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
        if launch.host_mib:
            free = await asyncio.to_thread(self._host_ram_free, order.device)
            if free is not None and free < launch.host_mib:
                return (ReasonCode.INSUFFICIENT_MEMORY,
                        f"this host has {free} MiB of RAM free; {order.model or 'the model'}'s "
                        f"KV cache tier holds {launch.host_mib} MiB")
        return None

    def _host_ram_free(self, device) -> Optional[int]:
        """System RAM free now, in MiB: as its agent's CPU slice says, else as this machine's
        CPU probe reads it (blocking: run off the loop); None when it cannot be read."""
        free = self._agent.host_ram_free(device)
        if free is not None:
            return free
        try:
            host = DEVICE_PROBES.get("cpu")().effective_devices()[0]
        except (DeviceError, IndexError, KeyError):
            return None
        return host.free_mib if host.memory_known else None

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
            await self._stop_process(replica_id, reason or "unloaded by the coordinator")
            if self._book.generation(replica_id) == generation:
                self._book.forget(replica_id)
        self._emit(EventKind.STOPPED, replica_id, generation)

    async def _stop_process(self, replica_id: str, reason: str) -> None:
        process = self._book.process(replica_id)
        pid = process.pid if process is not None else 0
        await self._agent.unload(replica_id, reason)
        if self._ledger is not None and pid:
            self._ledger.forget(pid)

    async def _unload_all(self, reason: str) -> None:
        for task in list(self._tasks):
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        await asyncio.gather(*(self._stop_process(p.replica_id, reason)
                               for p in self._book.processes()), return_exceptions=True)
