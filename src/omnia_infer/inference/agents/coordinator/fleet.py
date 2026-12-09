"""The agent processes ``serve --agents per-gpu`` starts on this host, one per GPU and one for the
CPU, and keeps running (§5.5, phase 2).

Holds: ``AgentSpec`` (one agent process to run), ``AgentFleet`` (starts, watches, restarts,
fences and stops them).

An agent that exits is lost at once (no lease to wait out), the engines it left are ended
(``ProcessTree.end_orphans``, by the leaders it last reported), and it is started again after a
backoff that doubles while it keeps failing before it registers. An agent that stays lost but
alive (paused, or cut off) for ``fence_after_leases`` leases is killed and started again.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import logging
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Callable, ClassVar, Mapping, Optional, Sequence

from omnia_infer.core.process.tree import ProcessTree
from omnia_infer.inference.agents.protocol import SECRET_ENV

if TYPE_CHECKING:
    from omnia_infer.devices import DeviceProbe
    from omnia_infer.inference.agents.coordinator.directory import AgentDirectory

_LOG = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class AgentSpec:
    """One agent process: its id, the slice it covers, and the device indices it owns there
    (none: the whole slice)."""

    agent_id: str
    slice_name: str
    indices: tuple[int, ...] = ()

    @property
    def log_name(self) -> str:
        return f"agent-{self.agent_id}.log"


@dataclasses.dataclass
class _Member:
    """One agent process as the fleet runs it."""

    spec: AgentSpec
    backoff: float
    tree: Optional[ProcessTree] = None
    #: When to start it again; None while it runs (or once the fleet stops).
    restart_at: Optional[float] = None
    #: The epoch its latest session had when this process was started (0: none).
    epoch_at_start: int = 0
    #: It was killed for staying lost: its exit is not a loss of its own.
    fenced: bool = False


class AgentFleet:
    """Runs one process per :class:`AgentSpec`, each given ``command_line(spec, url)`` and the
    run's secret in its environment (never in its argv)."""

    #: How often the processes are looked at.
    watch_seconds: ClassVar[float] = 0.25
    #: The first wait before an exited agent is started again; it doubles up to the maximum
    #: while the agent keeps exiting before it registers.
    restart_seconds: ClassVar[float] = 5.0
    max_restart_seconds: ClassVar[float] = 60.0
    #: Leases an agent may stay lost but alive before it is killed and started again.
    fence_after_leases: ClassVar[int] = 3
    #: How long :meth:`stop` waits for each agent to unload its replicas and exit.
    stop_grace_seconds: ClassVar[float] = 30.0

    @staticmethod
    def plan(probes: Mapping[str, "DeviceProbe"],
             gpu_slice: Optional[str]) -> tuple[AgentSpec, ...]:
        """One agent per device of ``gpu_slice`` this server may use (its probe's ``indices``),
        then one for the CPU.

        Raises:
            DeviceError: the GPUs could not be read.
        """
        specs = []
        if gpu_slice is not None and gpu_slice in probes:
            specs += [AgentSpec(f"{gpu_slice}-{d.index}", gpu_slice, (d.index,))
                      for d in probes[gpu_slice].effective_devices()]
        if "cpu" in probes:
            specs.append(AgentSpec("cpu", "cpu"))
        return tuple(specs)

    def __init__(self, plan: Sequence[AgentSpec],
                 command_line: Callable[[AgentSpec, str], Sequence[str]],
                 directory: "AgentDirectory", *, secret: str, logs_dir: Path,
                 process_tree: Optional[type[ProcessTree]] = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        """``process_tree``: how each agent's process is held (this platform's by default)."""
        self._members = [_Member(spec, self.restart_seconds) for spec in plan]
        self._command_line = command_line
        self._directory = directory
        self._secret = secret
        self._logs_dir = logs_dir
        self._process_tree = process_tree or ProcessTree.for_platform()
        self._clock = clock
        self._url = ""
        self._stopping = False
        self._watch: Optional[asyncio.Task] = None
        #: Trees that have exited, to let go of (a Windows job's handle) when the fleet stops.
        self._ended: list[ProcessTree] = []

    @property
    def specs(self) -> tuple[AgentSpec, ...]:
        return tuple(m.spec for m in self._members)

    def pid_of(self, agent_id: str) -> int:
        """The running process of ``agent_id``; 0 when there is none."""
        member = next((m for m in self._members if m.spec.agent_id == agent_id), None)
        return member.tree.pid if member is not None and member.tree is not None else 0

    async def start(self, coordinator_url: str) -> None:
        """Start every agent, pointed at ``coordinator_url``, and watch them. Does not wait for
        them to register: the coordinator serves only once its startup is over."""
        self._url = coordinator_url
        for member in self._members:
            self._spawn(member)
        self._watch = asyncio.ensure_future(self._watching())

    def _spawn(self, member: _Member) -> None:
        argv = list(self._command_line(member.spec, self._url))
        env = dict(os.environ)
        env[SECRET_ENV] = self._secret
        self._logs_dir.mkdir(parents=True, exist_ok=True)
        with open(self._logs_dir / member.spec.log_name, "ab") as log:
            member.tree = self._process_tree.launch(argv, env=env, stdout=log, stderr=log)
        session = self._directory.session(member.spec.agent_id)
        member.epoch_at_start = session.epoch if session is not None else 0
        member.restart_at, member.fenced = None, False
        _LOG.info("agent %s started (pid %d)", member.spec.agent_id, member.tree.pid)

    async def _watching(self) -> None:
        while True:
            await asyncio.sleep(self.watch_seconds)
            self.check()

    def check(self) -> None:
        """Look at every agent once: start one whose restart is due, handle one that exited,
        and kill one that has stayed lost but alive too long."""
        now = self._clock()
        for member in self._members:
            if member.tree is None:
                if member.restart_at is not None and now >= member.restart_at \
                        and not self._stopping:
                    self._spawn(member)
                continue
            code = member.tree.poll()
            session = self._directory.session(member.spec.agent_id)
            if code is not None:
                self._exited(member, code, now)
            elif session is not None and not session.lost \
                    and session.epoch > member.epoch_at_start:
                member.backoff = self.restart_seconds  # it registered: its failures are over
            elif self._stayed_lost(member, session, now):
                member.fenced = True
                member.tree.kill()
                self._process_tree.end_orphans(session.pids())
                self._directory.fence(member.spec.agent_id)

    def _stayed_lost(self, member: _Member, session, now: float) -> bool:
        """Whether ``member``'s own session (one it registered since it started, not its last
        run's) has been lost for ``fence_after_leases`` leases while the process lives on."""
        return (session is not None and session.lost and not member.fenced
                and session.epoch > member.epoch_at_start and session.lost_at is not None
                and now - session.lost_at
                >= self.fence_after_leases * self._directory.lease_seconds)

    def _exited(self, member: _Member, code: int, now: float) -> None:
        """``member``'s process exited with ``code``: end the engines it left unless it stopped
        them itself (code 0), lose it, and start it again after the backoff."""
        session = self._directory.session(member.spec.agent_id)
        if code != 0 and session is not None:
            self._process_tree.end_orphans(session.pids())
        if not member.fenced:
            self._directory.lose(member.spec.agent_id, "exited")
        self._ended.append(member.tree)
        member.tree, member.fenced = None, False
        if self._stopping:
            return
        member.restart_at = now + member.backoff
        _LOG.warning("agent %s exited with code %s; starting it again in %.1fs",
                     member.spec.agent_id, code, member.backoff)
        member.backoff = min(member.backoff * 2, self.max_restart_seconds)

    async def stop(self) -> None:
        """Ask every agent to stop (each unloads its replicas and exits), kill those still
        running after :attr:`stop_grace_seconds`, and end the engines a killed one left."""
        self._stopping = True
        watch, self._watch = self._watch, None
        if watch is not None:
            watch.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await watch
        running = [m for m in self._members if m.tree is not None and m.tree.poll() is None]
        for member in running:
            member.tree.terminate()
        stopped = await asyncio.gather(*(m.tree.exited(within=self.stop_grace_seconds)
                                         for m in running))
        for member, done in zip(running, stopped, strict=True):
            if not done:
                _LOG.warning("agent %s did not stop in time; it is killed",
                             member.spec.agent_id)
                member.tree.kill()
                await member.tree.exited(within=5.0)
        for member in self._members:
            if member.tree is not None:
                self._exited(member, member.tree.poll() or 0, self._clock())
        ended, self._ended = self._ended, []
        await asyncio.gather(*(tree.gone(within=5.0) for tree in ended))
