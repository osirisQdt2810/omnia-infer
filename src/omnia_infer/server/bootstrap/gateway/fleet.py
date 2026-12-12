"""``GatewayWorkers``: the gateway worker processes a supervisor runs (0.18, D27-D30): started,
watched, fenced, restarted and drained, as ``AgentFleet`` runs the agents.

A worker that exits is forgotten at once (the channel releases everything it held, and its quota
holdings go) and started again after a backoff of 1 s that doubles, to 30 s, while it keeps
failing before it says ``Ready``. A worker that has stopped answering pings for
:attr:`GatewayWorkers.fence_seconds` (stopped, or its loop stalled), or that never connects, is
killed, forgotten and started again: fenced. Draining tells every worker to stop accepting and
finish, and waits, with no bound, for each to exit; :meth:`GatewayWorkers.kill` ends them at
once (a second signal).

Each worker gets the listening socket (POSIX: its descriptor alone; Windows: in ``Welcome``),
the run's secret and the log format in its environment, and the supervisor's stderr (a file of
its own under ``logs/`` where there is none, as under ``pythonw``).

Holds: ``GatewayWorkerSpec`` (one worker to run) and ``GatewayWorkers``.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import logging
import os
import subprocess
import sys
import time
from typing import IO, TYPE_CHECKING, Callable, ClassVar, Optional

from omnia_infer.core.home.tables import LOG_FORMAT_ENV
from omnia_infer.core.process.tree import ProcessTree
from omnia_infer.server.bootstrap.commands.node.gateway import SECRET_ENV

if TYPE_CHECKING:
    from pathlib import Path

    from omnia_infer.server.bootstrap.gateway.handoff import SharedListener
    from omnia_infer.server.services.gateway import GatewayChannel
    from omnia_infer.server.services.metrics import GatewayProcessMetrics

_LOG = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class GatewayWorkerSpec:
    """One gateway worker process: its id, ``gw-<n>``."""

    worker_id: str

    @property
    def log_name(self) -> str:
        return f"gateway-{self.worker_id}.log"


@dataclasses.dataclass
class _Member:
    """One worker as the fleet runs it."""

    spec: GatewayWorkerSpec
    backoff: float
    tree: Optional[ProcessTree] = None
    #: When to start it again; None while it runs (or once the fleet drains).
    restart_at: Optional[float] = None
    started_at: float = 0.0
    #: It said ``Ready`` since it was started: its failures are over.
    was_ready: bool = False
    #: It was killed for going silent: its exit is a fence, not a crash.
    fenced: bool = False


class GatewayWorkers:
    """Runs ``count`` gateway workers, each given ``command_line(spec)``."""

    #: The first wait before an exited worker is started again; it doubles up to the maximum
    #: while the worker keeps exiting before it says Ready.
    restart_seconds: ClassVar[float] = 1.0
    max_restart_seconds: ClassVar[float] = 30.0
    #: How often the processes are looked at.
    watch_seconds: ClassVar[float] = 0.25
    #: How long a connected worker may leave pings unanswered before it is fenced.
    fence_seconds: ClassVar[float] = 5.0
    #: How long a started worker may take to connect at all before it is fenced.
    connect_seconds: ClassVar[float] = 60.0

    def __init__(self, count: int, command_line: Callable[[GatewayWorkerSpec], list[str]],
                 channel: "GatewayChannel", listener: "SharedListener", *, secret: str,
                 log_format: str, logs_dir: Optional["Path"] = None,
                 metrics: Optional["GatewayProcessMetrics"] = None,
                 process_tree: Optional[type[ProcessTree]] = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        """``process_tree``: how each worker's process is held (this platform's by default);
        ``clock``: the channel's, the one its pongs are timed by."""
        self._members = [_Member(GatewayWorkerSpec(f"gw-{n}"), self.restart_seconds)
                         for n in range(count)]
        self._command_line = command_line
        self._channel = channel
        self._listener = listener
        self._secret = secret
        self._log_format = log_format
        self._logs_dir = logs_dir
        self._metrics = metrics
        self._process_tree = process_tree or ProcessTree.for_platform()
        self._clock = clock
        self._draining = False
        self._watch: Optional[asyncio.Task] = None
        #: Trees that have exited, to let go of (a Windows job's handle) once drained.
        #: Exited workers' trees being reaped (their members, a Windows job's handle).
        self._reaping: set[asyncio.Task] = set()

    @property
    def specs(self) -> tuple[GatewayWorkerSpec, ...]:
        return tuple(m.spec for m in self._members)

    def pid_of(self, worker_id: str) -> int:
        """The running process of ``worker_id``; 0 when there is none."""
        member = next((m for m in self._members if m.spec.worker_id == worker_id), None)
        return member.tree.pid if member is not None and member.tree is not None else 0

    def counts(self) -> dict[str, int]:
        """Workers by state: ``ready``, ``starting`` (not ready yet, or between runs) and
        ``draining``."""
        ready = self._channel.ready()
        counts = {"ready": 0, "starting": 0, "draining": 0}
        for member in self._members:
            alive = member.tree is not None
            if self._draining:
                counts["draining"] += alive
            elif alive and member.spec.worker_id in ready:
                counts["ready"] += 1
            else:
                counts["starting"] += 1
        return counts

    # --- running -------------------------------------------------------------------------------
    async def start(self) -> None:
        """Start every worker, and watch them. Does not wait for them to be ready."""
        for member in self._members:
            self._spawn(member)
        self._watch = asyncio.ensure_future(self._watching())

    def _spawn(self, member: _Member) -> None:
        env = dict(os.environ)
        env[SECRET_ENV] = self._secret
        env[LOG_FORMAT_ENV] = self._log_format
        fd = self._listener.inherit_fd()
        with self._stderr(member) as stderr:
            member.tree = self._process_tree.launch(
                self._command_line(member.spec), env=env, stdout=subprocess.DEVNULL,
                stderr=stderr, pass_fds=(fd,) if fd is not None else ())
        member.started_at = self._clock()
        member.restart_at, member.fenced, member.was_ready = None, False, False
        _LOG.info("gateway worker %s started (pid %d)", member.spec.worker_id, member.tree.pid)

    @contextlib.contextmanager
    def _stderr(self, member: _Member):
        """The supervisor's own stderr (None: shared), or a log file of the worker's own where
        there is none to share."""
        if sys.stderr is not None or self._logs_dir is None:
            yield None
            return
        self._logs_dir.mkdir(parents=True, exist_ok=True)
        log: IO[bytes]
        with open(self._logs_dir / member.spec.log_name, "ab") as log:
            yield log

    async def _watching(self) -> None:
        while True:
            await asyncio.sleep(self.watch_seconds)
            self.check()

    def check(self) -> None:
        """Look at every worker once: start one whose restart is due, forget and schedule one
        that exited, and fence one that has gone silent (or never connected)."""
        now = self._clock()
        connected, ready = self._channel.connected(), self._channel.ready()
        for member in self._members:
            worker_id = member.spec.worker_id
            if member.tree is None:
                if member.restart_at is not None and now >= member.restart_at \
                        and not self._draining:
                    self._spawn(member)
                continue
            code = member.tree.poll()
            if code is not None:
                self._exited(member, code, now)
                continue
            if worker_id in ready and not member.was_ready:
                member.was_ready = True
                member.backoff = self.restart_seconds
            last = connected.get(worker_id)
            silent = (now - last > self.fence_seconds if last is not None
                      else now - member.started_at > self.connect_seconds)
            if silent and not member.fenced and not self._draining:
                member.fenced = True
                _LOG.warning("gateway worker %s has not answered for %.1fs: fenced",
                             worker_id, now - (last if last is not None else member.started_at))
                member.tree.kill()
                self._channel.forget(worker_id)

    def _exited(self, member: _Member, code: int, now: float) -> None:
        """``member`` exited with ``code``: forget it, and start it again after its backoff."""
        self._channel.forget(member.spec.worker_id)
        reason = "fenced" if member.fenced else "exited"
        self._reap(member.tree)
        member.tree = None
        if self._draining:
            return
        member.restart_at = now + member.backoff
        _LOG.warning("gateway worker %s %s (code %s); starting it again in %.1fs",
                     member.spec.worker_id, reason, code, member.backoff)
        member.backoff = min(member.backoff * 2, self.max_restart_seconds)
        if self._metrics is not None:
            self._metrics.restarted(reason)

    # --- stopping ------------------------------------------------------------------------------
    def begin_drain(self) -> None:
        """Tell every worker to drain (stop accepting, finish, exit); start none again."""
        if self._draining:
            return
        self._draining = True
        self._channel.drain_all()

    async def drain(self) -> None:
        """Drain every worker and wait, with no bound, for each to exit (:meth:`kill` ends the
        wait at once)."""
        self.begin_drain()
        watch, self._watch = self._watch, None
        if watch is not None:
            watch.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await watch
        while True:
            for member in self._members:
                if member.tree is not None and member.tree.poll() is not None:
                    self._exited(member, member.tree.poll() or 0, self._clock())
            if all(member.tree is None for member in self._members):
                break
            await asyncio.sleep(self.watch_seconds)
        await asyncio.gather(*list(self._reaping))

    def _reap(self, tree: "ProcessTree") -> None:
        """Release an exited worker's tree now, not at shutdown: on Windows each holds a job
        handle until ``gone()`` closes it, so restarts would pile them up."""
        task = asyncio.ensure_future(tree.gone(within=5.0))
        self._reaping.add(task)
        task.add_done_callback(self._reaping.discard)

    def kill(self) -> None:
        """End every worker now (a second signal while draining)."""
        for member in self._members:
            if member.tree is not None:
                member.tree.kill()
