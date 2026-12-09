"""``AgentDirectory``: every agent process that has registered with this coordinator, by id: their
sessions and leases, and the one place an agent is declared lost (§5.2).

Holds: ``AgentMetrics`` (the agents as ``/metrics`` shows them, ``serve --agents per-gpu``
only: a desktop's ``/metrics`` never changes), ``AgentDirectory``.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import logging
import time
from typing import TYPE_CHECKING, Callable, ClassVar, Iterable, Mapping, Optional

from omnia_infer.inference.agents.coordinator.session import AgentSession
from omnia_infer.inference.agents.protocol import (
    Beat,
    CommandBatch,
    CommandPoll,
    Lease,
    Registration,
    Report,
    UnloadCommand,
)

if TYPE_CHECKING:
    from omnia_infer.core.telemetry import MetricRegistry

_LOG = logging.getLogger(__name__)


class AgentMetrics:
    """``omnia_infer_agents{state}`` and ``omnia_infer_agent_losses_total{agent,reason}``. The
    ``agent`` label takes only the ids the fleet started (GPUs + 1); any other is ``other``."""

    def __init__(self, registry: "MetricRegistry", directory_view: Callable[[], tuple[int, int]],
                 *, agents: Iterable[str] = ()) -> None:
        """``directory_view()``: ``(live, lost)`` right now."""
        self._view = directory_view
        self._agents = frozenset(agents)
        registry.gauge("omnia_infer_agents",
                       "Node agent processes: live (holding a lease) or lost.",
                       ("state",), self._read)
        self._losses = registry.counter(
            "omnia_infer_agent_losses_total",
            "Node agents lost: its lease ran out, its process exited, it registered again "
            "(replaced), or it was killed after staying lost (fenced).", ("agent", "reason"))

    def _read(self) -> list[tuple[Mapping[str, str], float]]:
        live, lost = self._view()
        return [({"state": "live"}, float(live)), ({"state": "lost"}, float(lost))]

    def lost(self, agent_id: str, reason: str) -> None:
        self._losses.inc(agent=agent_id if agent_id in self._agents else "other", reason=reason)


class AgentDirectory:
    """Registers agents (a new epoch each time), renews their leases on each report, hands them
    their commands, and loses them: when a lease runs out (its own watch), when the fleet sees
    the process exit, or when the agent registers again. Each loss is counted and told to the
    listeners (``ModelManager.revive``), unless the directory is closed (shutting down)."""

    #: How many times a heartbeat the watch looks for expired leases.
    watch_per_heartbeat: ClassVar[int] = 4

    def __init__(self, *, lease_seconds: float = 5.0, heartbeat_seconds: float = 1.0,
                 poll_seconds: float = 2.0, clock: Callable[[], float] = time.monotonic,
                 metrics: Optional[AgentMetrics] = None) -> None:
        self.lease_seconds = lease_seconds
        self.heartbeat_seconds = heartbeat_seconds
        self.poll_seconds = poll_seconds
        self.metrics = metrics
        self._clock = clock
        self._sessions: dict[str, AgentSession] = {}
        self._epochs = itertools.count(1)
        self._listeners: list[Callable[[str], None]] = []
        self._closed = False
        self._watch: Optional[asyncio.Task] = None

    # --- the three calls -------------------------------------------------------------------------
    def register(self, registration: Registration) -> Lease:
        """A new session for ``registration.agent_id``, replacing (and losing) any live one. Its
        snapshot replaces whatever was held for it, and every replica it reports running is
        ordered to unload: v1 adopts nothing."""
        agent_id = registration.agent_id
        old = self._sessions.get(agent_id)
        if old is not None and not old.lost:
            self._lose(old, "replaced")
        epoch = next(self._epochs)
        session = AgentSession(agent_id, epoch, registration,
                               expires_at=self._clock() + self.lease_seconds)
        self._sessions[agent_id] = session
        running = session.running()
        for replica in running:
            session.send(unload=UnloadCommand(replica.replica_id, replica.generation,
                                              "not adopted after registering again"))
        devices = sum(len(s.devices) for s in registration.snapshot.slices)
        _LOG.info("agent %s registered (epoch %d, %d device(s), %d replica(s) to unload)",
                  agent_id, epoch, devices, len(running))
        return Lease(epoch, self.lease_seconds, self.heartbeat_seconds, self.poll_seconds)

    def report(self, report: Report) -> Beat:
        """Apply ``report`` and renew the lease; ``reregister`` for an epoch it does not hold
        live."""
        session = self._current(report.agent_id, report.epoch)
        if session is None:
            return Beat(reregister=True)
        session.apply(report, expires_at=self._clock() + self.lease_seconds)
        return Beat()

    async def commands(self, poll: CommandPoll) -> CommandBatch:
        """The commands not yet acknowledged (a long-poll of up to ``poll_seconds``);
        ``reregister`` for an epoch it does not hold live, or once it is lost meanwhile."""
        session = self._current(poll.agent_id, poll.epoch)
        if session is None:
            return CommandBatch(reregister=True)
        commands = await session.take(poll.acked, self.poll_seconds)
        if session.lost:
            return CommandBatch(reregister=True)
        return CommandBatch(commands)

    def _current(self, agent_id: str, epoch: int) -> Optional[AgentSession]:
        session = self._sessions.get(agent_id)
        if session is None or session.lost or session.epoch != epoch:
            return None
        return session

    # --- reads -----------------------------------------------------------------------------------
    def sessions(self) -> tuple[AgentSession, ...]:
        """Every live session, in the order the agents first registered."""
        return tuple(s for s in self._sessions.values() if not s.lost)

    def session(self, agent_id: str) -> Optional[AgentSession]:
        """``agent_id``'s latest session, live or lost; None when it never registered."""
        return self._sessions.get(agent_id)

    def host_of(self, device_id: str) -> Optional[AgentSession]:
        """The live session whose agent holds ``device_id``."""
        return next((s for s in self.sessions() if s.holds(device_id)), None)

    def counts(self) -> tuple[int, int]:
        """``(live, lost)``: agents holding a lease, and agents whose latest session is lost."""
        live = sum(1 for s in self._sessions.values() if not s.lost)
        return live, len(self._sessions) - live

    # --- losing an agent -------------------------------------------------------------------------
    def on_lost(self, listener: Callable[[str], None]) -> None:
        """Call ``listener(agent_id)`` after each agent lost (never once :meth:`close` d)."""
        self._listeners.append(listener)

    def lose(self, agent_id: str, reason: str) -> None:
        """Lose ``agent_id``'s live session; nothing when there is none (idempotent)."""
        session = self._sessions.get(agent_id)
        if session is not None and not session.lost:
            self._lose(session, reason)

    def fence(self, agent_id: str) -> None:
        """``agent_id`` stayed lost but alive, and is killed: counted as ``fenced``."""
        _LOG.warning("agent %s stayed lost; it is killed and started again", agent_id)
        if self.metrics is not None:
            self.metrics.lost(agent_id, "fenced")

    def _lose(self, session: AgentSession, reason: str) -> None:
        replicas = len(session.running())
        session.lose(reason, at=self._clock())
        if self._closed:
            _LOG.info("agent %s ended (%s)", session.agent_id, reason)
            return
        if self.metrics is not None:
            self.metrics.lost(session.agent_id, reason)
        _LOG.warning("agent %s lost (%s); %d replica(s) to re-place", session.agent_id, reason,
                     replicas)
        for listener in self._listeners:
            try:
                listener(session.agent_id)
            except Exception:  # noqa: BLE001 - one listener's fault never stops the watch
                _LOG.exception("a listener of agent %s's loss failed", session.agent_id)

    def expire(self) -> None:
        """Lose every live session whose lease has run out; nothing once closed (the agents
        are being stopped, and stop reporting)."""
        if self._closed:
            return
        now = self._clock()
        for session in self.sessions():
            if now > session.expires_at:
                self._lose(session, "lease")

    # --- life ------------------------------------------------------------------------------------
    def start(self) -> None:
        """Watch the leases, :attr:`watch_per_heartbeat` times a heartbeat."""
        if self._watch is None:
            self._watch = asyncio.ensure_future(self._watching())

    async def _watching(self) -> None:
        while True:
            await asyncio.sleep(self.heartbeat_seconds / self.watch_per_heartbeat)
            self.expire()

    async def stop(self) -> None:
        watch, self._watch = self._watch, None
        if watch is not None:
            watch.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await watch

    def close(self) -> None:
        """Shutting down: an agent that ends from now on is no loss, told to nobody nor
        counted, and leases no longer run out."""
        self._closed = True
