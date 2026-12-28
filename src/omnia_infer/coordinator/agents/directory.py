"""``AgentDirectory``: every agent process that has registered with this coordinator, by id: their
sessions and leases, and the one place an agent is declared lost (§5.2).

An agent of this host is known by the run's secret; another machine's (a node, 0.14) by its node
token, whose name is the node: it must register under that name, meet this coordinator's terms
(:class:`NodeTerms`: the same minor version and platform), and say where its proxy is. Its session
gets a lease of its own, a data token for its proxy, and an epoch from a base drawn at random for
each run of the coordinator, so a node that outlived a restart never reuses an epoch.

Holds: ``AgentRefused``, ``NodeTerms``, ``AgentMetrics`` (the agents as ``/metrics`` shows them,
``serve --agents per-gpu`` or nodes only: a desktop's ``/metrics`` never changes),
``AgentDirectory``.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import itertools
import logging
import secrets
import time
from typing import TYPE_CHECKING, Callable, ClassVar, Iterable, Mapping, Optional

from omnia_infer.coordinator.agents.sessions.session import AgentSession
from omnia_infer.core.contracts.agent.protocol import (
    AgentPaths,
    Beat,
    CommandBatch,
    CommandPoll,
    Lease,
    Registration,
    Report,
    UnloadCommand,
)

if TYPE_CHECKING:
    from omnia_infer.coordinator.agents.sessions.dataplane import NodeRoutes
    from omnia_infer.core.contracts.engine.launch import HostPaths
    from omnia_infer.core.telemetry import MetricRegistry

_LOG = logging.getLogger(__name__)
#: One remote node as ``/metrics`` shows it: its name, live, seconds since its last report, its
#: running replicas, and whether it drains.
NodeRow = tuple[str, bool, float, int, bool]


class AgentRefused(PermissionError):
    """A node may not register: another name than its token's, another version or platform than
    this coordinator's, or no secure proxy. Registering again cannot help (403)."""


@dataclasses.dataclass(frozen=True)
class NodeTerms:
    """What a node must share with this coordinator in 0.14: the ``major.minor`` version and the
    platform (``linux/cuda``), as its launches are built from this host's environment; and the
    slices it may offer (none named: any)."""

    version: str
    platform: str
    slices: tuple[str, ...] = ()

    @staticmethod
    def minor(version: str) -> str:
        """``0.14.2`` -> ``0.14``."""
        return ".".join(version.split(".")[:2])

    def refusal(self, registration: Registration) -> str:
        """Why ``registration`` does not meet these terms; "" when it does."""
        if self.minor(registration.agent_version) != self.version:
            return (f"agent version {registration.agent_version or '?'} is not this "
                    f"coordinator's {self.version}")
        if registration.platform != self.platform:
            return (f"platform {registration.platform or '?'} is not this coordinator's "
                    f"{self.platform}")
        return ""


class AgentMetrics:
    """``omnia_infer_agents{state}`` and ``omnia_infer_agent_losses_total{agent,reason}``, and with
    nodes ``omnia_infer_node_up``, ``omnia_infer_node_report_age_seconds`` and
    ``omnia_infer_node_replicas`` (``{node}``). The ``agent`` label takes only the ids the fleet
    started (GPUs + 1) and the names of issued node tokens; any other is ``other``."""

    def __init__(self, registry: "MetricRegistry", directory_view: Callable[[], tuple[int, int]],
                 *, agents: Iterable[str] = (),
                 nodes: Optional[Callable[[], Iterable[NodeRow]]] = None,
                 node_names: Callable[[], Iterable[str]] = tuple) -> None:
        """``directory_view()``: ``(live, lost)`` right now; ``nodes()``: one row per node
        (None: no nodes, and no node families); ``node_names()``: the issued node tokens'."""
        self._view = directory_view
        self._agents = frozenset(agents)
        self._node_names = node_names
        registry.gauge("omnia_infer_agents",
                       "Node agent processes: live (holding a lease) or lost.",
                       ("state",), self._read)
        self._losses = registry.counter(
            "omnia_infer_agent_losses_total",
            "Node agents lost: its lease ran out, its process exited, it registered again "
            "(replaced), it was killed after staying lost (fenced), its proxy could not be "
            "reached (unreachable), or its token was revoked.", ("agent", "reason"))
        if nodes is not None:
            self._nodes = nodes
            registry.gauge("omnia_infer_node_up", "A remote node: 1 live, 0 lost.", ("node",),
                           lambda: self._rows(1))
            registry.gauge("omnia_infer_node_report_age_seconds",
                           "Seconds since a remote node last reported.", ("node",),
                           lambda: self._rows(2))
            registry.gauge("omnia_infer_node_replicas",
                           "Replicas a remote node runs, as it last reported.", ("node",),
                           lambda: self._rows(3))
            registry.gauge("omnia_infer_node_draining",
                           "A remote node: 1 while it drains (told to stop), else 0.",
                           ("node",), lambda: self._rows(4))

    def _read(self) -> list[tuple[Mapping[str, str], float]]:
        live, lost = self._view()
        return [({"state": "live"}, float(live)), ({"state": "lost"}, float(lost))]

    def _rows(self, column: int) -> list[tuple[Mapping[str, str], float]]:
        return [({"node": row[0]}, float(row[column])) for row in self._nodes()]

    def lost(self, agent_id: str, reason: str) -> None:
        known = agent_id in self._agents or agent_id in set(self._node_names())
        self._losses.inc(agent=agent_id if known else "other", reason=reason)


class AgentDirectory:
    """Registers agents (a new epoch each time), renews their leases on each report, hands them
    their commands, and loses them: when a lease runs out (its own watch), when the fleet sees
    the process exit, when a node's proxy stays out of reach, or when the agent registers again.
    Each loss is counted and told to the listeners (``ModelManager.revive``), unless the
    directory is closed (shutting down)."""

    #: How many times a heartbeat the watch looks for expired leases.
    watch_per_heartbeat: ClassVar[int] = 4
    #: A node reports this many times a lease.
    node_beats_per_lease: ClassVar[int] = 5

    def __init__(self, *, lease_seconds: float = 5.0, heartbeat_seconds: float = 1.0,
                 poll_seconds: float = 2.0, node_lease_seconds: float = 5.0,
                 terms: Optional[NodeTerms] = None, routes: Optional["NodeRoutes"] = None,
                 paths: Optional["HostPaths"] = None,
                 issued: Optional[Callable[[str], bool]] = None,
                 epoch_start: Optional[int] = None, clock: Callable[[], float] = time.monotonic,
                 metrics: Optional[AgentMetrics] = None) -> None:
        """``node_lease_seconds``, ``terms``, ``routes`` (to the nodes' proxies), ``paths`` (this
        host's folders, by token in what a node is sent) and ``issued(node)`` (whether its
        token is still issued, so an expiry says ``revoked``) are for nodes. ``epoch_start``:
        the first epoch (a random 30-bit base when None)."""
        self.lease_seconds = lease_seconds
        self.heartbeat_seconds = heartbeat_seconds
        self.poll_seconds = poll_seconds
        self.node_lease_seconds = node_lease_seconds
        self.terms = terms
        self.routes = routes
        self.paths = paths
        self.metrics = metrics
        self._issued = issued
        self._clock = clock
        self._sessions: dict[str, AgentSession] = {}
        start = epoch_start if epoch_start is not None else secrets.randbelow(2 ** 30) + 1
        self._epochs = itertools.count(start)
        self._listeners: list[Callable[[str], None]] = []
        self._closed = False
        self._watch: Optional[asyncio.Task] = None

    # --- the three calls -------------------------------------------------------------------------
    def register(self, registration: Registration, *, node: str = "") -> Lease:
        """A new session for ``registration.agent_id``, replacing (and losing) any live one. Its
        snapshot replaces whatever was held for it, and every replica it reports running is
        ordered to unload: v1 adopts nothing. ``node``: the node its credential names ("" for
        this host's own agent).

        Raises:
            AgentRefused: a node registering under another name, against the terms, or with no
                secure proxy; or an id another kind of agent holds.
        """
        agent_id = registration.agent_id
        if node:
            self._admit(registration, node)
        old = self._sessions.get(agent_id)
        if old is not None and old.node != node:
            raise AgentRefused(f"agent id {agent_id!r} is taken by another agent")
        if old is not None and not old.lost:
            if node:
                _LOG.warning("node %s registered again while live: one agent per token", node)
            self._lose(old, "replaced")
        epoch = next(self._epochs)
        lease = self.node_lease_seconds if node else self.lease_seconds
        beat = lease / self.node_beats_per_lease if node else self.heartbeat_seconds
        token = secrets.token_urlsafe(32) if node else ""
        session = AgentSession(agent_id, epoch, registration, expires_at=self._clock() + lease,
                               node=node, lease_seconds=lease, data_token=token,
                               routes=self.routes, paths=self.paths)
        self._sessions[agent_id] = session
        running = session.running()
        for replica in running:
            session.send(unload=UnloadCommand(replica.replica_id, replica.generation,
                                              "not adopted after registering again"))
        devices = sum(len(s.devices) for s in registration.snapshot.slices)
        _LOG.info("agent %s registered (epoch %d, %d device(s), %d replica(s) to unload)",
                  agent_id, epoch, devices, len(running))
        return Lease(epoch, lease, beat, self.poll_seconds, token)

    def _admit(self, registration: Registration, node: str) -> None:
        if registration.agent_id != node:
            raise AgentRefused(f"a token of node {node!r} cannot register as "
                               f"{registration.agent_id!r}")
        if not AgentPaths.secure(registration.data_url):
            raise AgentRefused(f"node {node} needs an https data_url, got "
                               f"{registration.data_url or 'none'}")
        if self.terms is None:
            return
        refusal = self.terms.refusal(registration)
        if refusal:
            raise AgentRefused(f"node {node}: {refusal}")
        offered = {s.name for s in registration.snapshot.slices}
        ignored = sorted(offered - set(self.terms.slices)) if self.terms.slices else []
        if ignored:
            _LOG.warning("node %s offers %s, not in [nodes] slices: ignored", node,
                         ", ".join(ignored))

    def report(self, report: Report, *, node: str = "") -> Beat:
        """Apply ``report`` and renew the lease; ``reregister`` for an epoch it does not hold
        live, or a session ``node`` does not own."""
        session = self._current(report.agent_id, report.epoch, node)
        if session is None:
            return Beat(reregister=True)
        session.apply(report, expires_at=self._clock() + session.lease_seconds)
        return Beat()

    async def commands(self, poll: CommandPoll, *, node: str = "") -> CommandBatch:
        """The commands not yet acknowledged (a long-poll of up to ``poll_seconds``);
        ``reregister`` for an epoch it does not hold live (or a session ``node`` does not own),
        or once it is lost meanwhile."""
        session = self._current(poll.agent_id, poll.epoch, node)
        if session is None:
            return CommandBatch(reregister=True)
        commands = await session.take(poll.acked, self.poll_seconds)
        if session.lost:
            return CommandBatch(reregister=True)
        return CommandBatch(commands)

    def holds(self, agent_id: str, epoch: int, node: str = "") -> bool:
        """Whether ``agent_id``'s session of ``epoch`` is live, and ``node``'s own."""
        return self._current(agent_id, epoch, node) is not None

    def _current(self, agent_id: str, epoch: int, node: str) -> Optional[AgentSession]:
        session = self._sessions.get(agent_id)
        if session is None or session.lost or session.epoch != epoch or session.node != node:
            return None
        return session

    # --- reads -----------------------------------------------------------------------------------
    def sessions(self) -> tuple[AgentSession, ...]:
        """Every live session, in the order the agents first registered."""
        return tuple(s for s in self._sessions.values() if not s.lost)

    def session(self, agent_id: str) -> Optional[AgentSession]:
        """``agent_id``'s latest session, live or lost; None when it never registered."""
        return self._sessions.get(agent_id)

    def nodes(self) -> tuple[AgentSession, ...]:
        """The latest session of every remote node, live or lost."""
        return tuple(s for s in self._sessions.values() if s.node)

    def node_rows(self) -> list[NodeRow]:
        """Every remote node as ``/metrics`` shows it."""
        now = self._clock()
        return [(s.node, not s.lost, max(0.0, now - s.reported_at), len(s.running()),
                 s.draining) for s in self.nodes()]

    def draining(self) -> frozenset[str]:
        """The ids of every device a draining agent holds (1.0)."""
        return frozenset(d.device.id for s in self.sessions() if s.draining
                         for slice_report in s.snapshot.slices for d in slice_report.devices)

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

    def lose(self, agent_id: str, reason: str, *, epoch: Optional[int] = None) -> None:
        """Lose ``agent_id``'s live session; nothing when there is none (idempotent), or when
        ``epoch`` names another one (an older session's failure never loses a newer one)."""
        session = self._sessions.get(agent_id)
        if session is not None and not session.lost \
                and (epoch is None or session.epoch == epoch):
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
        """Lose every live session whose lease has run out (a node whose token is no longer
        issued as ``revoked``); nothing once closed (the agents are being stopped, and stop
        reporting)."""
        if self._closed:
            return
        now = self._clock()
        for session in self.sessions():
            if now > session.expires_at:
                revoked = session.node and self._issued is not None \
                    and not self._issued(session.node)
                self._lose(session, "revoked" if revoked else "lease")

    # --- life ------------------------------------------------------------------------------------
    def start(self) -> None:
        """Watch the leases, :attr:`watch_per_heartbeat` times a heartbeat (a node's, when
        shorter)."""
        if self._watch is None:
            self._watch = asyncio.ensure_future(self._watching())

    async def _watching(self) -> None:
        beat = min(self.heartbeat_seconds, self.node_lease_seconds / self.node_beats_per_lease)
        pause = beat / self.watch_per_heartbeat
        while True:
            looked = self._clock()
            await asyncio.sleep(pause)
            late = self._clock() - looked - pause
            if late > beat:
                self._stood_still(late)
            self.expire()

    def _stood_still(self, seconds: float) -> None:
        """This process itself did not run for ``seconds`` (starved, or paused): it could take no
        report, and those sent meanwhile are still unread. That time counts against no lease."""
        latest = self._clock()
        _LOG.warning("the coordinator stood still for %.1fs: no lease ran meanwhile", seconds)
        for session in self.sessions():
            session.expires_at = min(session.expires_at + seconds,
                                     latest + session.lease_seconds)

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
