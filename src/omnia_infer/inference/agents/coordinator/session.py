"""``AgentSession``: one registration (one epoch) of one agent process, as the coordinator holds it:
its lease, its last snapshot, the commands queued for it, and the runs it was ordered."""

from __future__ import annotations

import asyncio
import contextlib
from typing import TYPE_CHECKING, Callable, ClassVar, Optional

from omnia_infer.inference.agents.coordinator.run import RemoteRun
from omnia_infer.inference.agents.node import AgentLost
from omnia_infer.inference.agents.protocol import (
    AgentEvent,
    Command,
    EventKind,
    PlaceCommand,
)

if TYPE_CHECKING:
    from omnia_infer.inference.agents.messages import (
        DeviceReport,
        LoadOrder,
        ReplicaLoad,
        ReplicaReport,
    )
    from omnia_infer.inference.agents.protocol import Registration, Report, Snapshot
    from omnia_infer.inference.engines.launch import WorkerLaunch


class AgentSession:
    """One registration of one agent process. A ``ReplicaHost``: :meth:`start` queues a
    ``place`` and hands back the run. Its state is replaced by each snapshot the agent reports
    (§5.2: the agent is the truth), and its runs are driven by the agent's events, in order."""

    #: Each event kind -> what it does to its run (a table, not an if-chain).
    _EVENTS: ClassVar[dict[EventKind, Callable[[RemoteRun, AgentEvent], None]]] = {
        EventKind.SPAWNED: lambda run, event: run.on_spawned(event.pid),
        EventKind.READY: lambda run, event: run.on_ready(),
        EventKind.FAILED: lambda run, event: run.on_failed(event.reason_code, event.detail),
        EventKind.STOPPED: lambda run, event: run.on_stopped(),
    }

    def __init__(self, agent_id: str, epoch: int, registration: "Registration", *,
                 expires_at: float) -> None:
        self.agent_id = agent_id
        self.epoch = epoch
        self.registration = registration
        #: What the agent last reported: replaced whole by each snapshot.
        self.snapshot: "Snapshot" = registration.snapshot
        #: When its lease runs out, on the directory's clock.
        self.expires_at = expires_at
        self.lost = False
        self.lost_reason = ""
        #: When it was lost, on the directory's clock.
        self.lost_at: Optional[float] = None
        self._outbox: list[Command] = []
        self._next_id = 1
        self._runs: dict[tuple[str, int], RemoteRun] = {}
        self._wake = asyncio.Event()
        #: Its engines' leaders when it was lost: what may be left running.
        self._orphans: tuple[int, ...] = ()

    # --- commands ------------------------------------------------------------------------------
    def start(self, order: "LoadOrder", launch: Optional["WorkerLaunch"]) -> RemoteRun:
        """Queue a ``place`` for ``order``; its run.

        Raises:
            AgentLost: the session is lost.
        """
        if self.lost:
            raise AgentLost(f"agent {self.agent_id} is gone ({self.lost_reason})")
        run = RemoteRun(self, order)
        self._runs[(order.replica_id, order.generation)] = run
        self.send(place=PlaceCommand(order, launch))
        return run

    def send(self, **body) -> int:
        """Queue one command (``place=`` or ``unload=``) and wake the agent's poll; its id, 0
        once the session is lost (nothing is sent to a lost agent)."""
        if self.lost:
            return 0
        command = Command(self._next_id, **body)
        self._next_id += 1
        self._outbox.append(command)
        self._wake.set()
        return command.command_id

    async def take(self, acked: int, wait: float) -> tuple[Command, ...]:
        """The commands after ``acked``, in order (at least once: they stay queued until
        acknowledged); waits up to ``wait`` seconds for one when there are none."""
        self._outbox = [c for c in self._outbox if c.command_id > acked]
        if not self._outbox and not self.lost:
            self._wake.clear()
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._wake.wait(), wait)
        return tuple(self._outbox)

    # --- what the agent reports ----------------------------------------------------------------
    def apply(self, report: "Report", *, expires_at: float) -> None:
        """Renew the lease; apply ``report``'s events in order, then its snapshot. A run ends
        once a snapshot after it spawned no longer shows it running; an event for a run this
        session does not hold (a stale generation) is ignored."""
        self.expires_at = expires_at
        for event in report.events:
            run = self._runs.get((event.replica_id, event.generation))
            handler = self._EVENTS.get(event.kind)
            if run is not None and handler is not None:
                handler(run, event)
        if report.snapshot is not None:
            self.snapshot = report.snapshot
            shown = {(r.replica_id, r.generation) for r in report.snapshot.replicas if r.running}
            for key, run in self._runs.items():
                if run.has_spawned and key not in shown:
                    run.on_ended()
        self._runs = {key: run for key, run in self._runs.items() if run.poll() is None}

    def lose(self, reason: str, at: Optional[float] = None) -> None:
        """Lose it: every run of it is lost, and nothing queued for it is sent."""
        if self.lost:
            return
        self._orphans = self.pids()
        self.lost, self.lost_reason, self.lost_at = True, reason, at
        self._outbox.clear()
        self._wake.set()
        runs, self._runs = list(self._runs.values()), {}
        for run in runs:
            run.on_lost(reason)

    # --- reads ---------------------------------------------------------------------------------
    def devices(self, slice_name: str) -> tuple["DeviceReport", ...]:
        """Its devices of ``slice_name``, as last reported."""
        return next((s.devices for s in self.snapshot.slices if s.name == slice_name), ())

    def holds(self, device_id: str) -> bool:
        return any(d.device.id == device_id for s in self.snapshot.slices for d in s.devices)

    def running(self) -> tuple["ReplicaReport", ...]:
        """Every replica it reported running."""
        return tuple(r for r in self.snapshot.replicas if r.running)

    def loads(self) -> tuple["ReplicaLoad", ...]:
        return self.snapshot.loads

    def pids(self) -> tuple[int, ...]:
        """The leaders of its engines that may be running (the last ones known once lost)."""
        if self.lost:
            return self._orphans
        pids = {r.pid for r in self.running() if r.pid}
        pids |= {run.pid for run in self._runs.values() if run.pid}
        return tuple(sorted(pids))
