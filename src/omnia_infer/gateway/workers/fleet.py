"""``GatewayWorkers``: the gateway worker processes a supervisor runs (0.18, D27-D30): started,
watched, fenced, restarted and drained, as ``AgentFleet`` runs the agents.

A worker that exits is forgotten at once (the channel releases everything it held, and its quota
holdings go) and started again after a backoff of 1 s that doubles, to 30 s, while it keeps
failing before it says ``Ready``. A worker that has stopped answering pings for
:attr:`GatewayWorkers.fence_seconds` once ready (stopped, or its loop stalled), or that is not
ready within :attr:`GatewayWorkers.connect_seconds`, is killed, forgotten and started again:
fenced. Draining tells every worker to stop accepting and
finish, and waits, with no bound, for each to exit; :meth:`GatewayWorkers.kill` ends them at
once (a second signal).

Each worker gets the listening socket (POSIX: its descriptor alone; Windows: in ``Welcome``),
the run's secret and the log format in its environment, and the supervisor's stderr (a file of
its own under ``logs/`` where there is none, as under ``pythonw``).

A recycle (1.0, D36) replaces the workers one at a time with no request failed: each slot's
replacement is started under the slot's other id (``gw-i`` and ``gw-(i+N)`` alternate, so a
replacement never shares a stream id with the worker it replaces), and the old worker is told
to drain only once the new one says ``Ready``; one that is not ready within
:attr:`GatewayWorkers.ready_seconds` aborts the recycle, the old worker kept. On Windows asyncio
ties the shared socket to the completion port of the first worker that accepts on it: only that
worker accepts, and once it is gone no other process can, 0.18's "a killed worker breaks the
socket". So there any worker's exit rebinds: every worker told to drain, the socket closed and
bound again on the same address, N new workers started on it; and a recycle is such a rebind
(the old acceptor's drain would leave the socket to nobody). A recycle's old worker that exits
is forgotten once its channel stream has nothing more to give (it said ``Bye``, or the stream
closed), so the final metrics it sends as it ends are kept, not lost to the process's reaping.

Holds: ``GatewayWorkerSpec`` (one worker to run), ``WorkerLine`` (what it asks of the
coordinator's channel) and ``GatewayWorkers``.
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
from typing import IO, TYPE_CHECKING, Callable, ClassVar, Collection, Mapping, Optional, Protocol

from omnia_infer.core.home.tables import LOG_FORMAT_ENV
from omnia_infer.core.process.tree import ProcessTree
from omnia_infer.gateway.workers.worker import SECRET_ENV

if TYPE_CHECKING:
    from pathlib import Path

    from omnia_infer.gateway.metrics import GatewayProcessMetrics
    from omnia_infer.gateway.workers.handoff import SharedListener

_LOG = logging.getLogger(__name__)


class WorkerLine(Protocol):
    """The coordinator's channel to the workers, as far as whoever keeps them running asks it."""

    def ready(self) -> Collection[str]: ...
    def connected(self) -> Mapping[str, float]: ...
    def settled(self, worker_id: str) -> bool: ...
    def drain(self, worker_id: str) -> None: ...
    def drain_all(self) -> None: ...
    def forget(self, worker_id: str) -> None: ...


@dataclasses.dataclass(frozen=True)
class GatewayWorkerSpec:
    """One gateway worker process: its id, ``gw-<n>``."""

    worker_id: str

    @property
    def log_name(self) -> str:
        return f"gateway-{self.worker_id}.log"

    def alternate(self, count: int) -> "GatewayWorkerSpec":
        """The other id of this slot among ``count`` workers: ``gw-i`` <-> ``gw-(i+count)``."""
        n = int(self.worker_id.rpartition("-")[2])
        return GatewayWorkerSpec(f"gw-{n + count if n < count else n - count}")


class _SocketLost(OSError):
    """A rebind could not bind the address again (already told to ``on_socket_lost``)."""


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
    #: How long a ready worker may leave pings unanswered before it is fenced (longer on
    #: Windows, whose small machines were seen leaving a healthy worker 5 s behind).
    fence_seconds: ClassVar[float] = 15.0 if os.name == "nt" else 5.0
    #: How long a started worker may take to connect at all before it is fenced.
    connect_seconds: ClassVar[float] = 60.0
    #: How long a recycle waits for a replacement's ``Ready`` before it gives up.
    ready_seconds: ClassVar[float] = 60.0
    #: How long a rebind keeps trying to bind the address again.
    rebind_seconds: ClassVar[float] = 30.0

    def __init__(self, count: int, command_line: Callable[[GatewayWorkerSpec], list[str]],
                 channel: "WorkerLine", listener: "SharedListener", *, secret: str,
                 log_format: str, logs_dir: Optional["Path"] = None,
                 metrics: Optional["GatewayProcessMetrics"] = None,
                 process_tree: Optional[type[ProcessTree]] = None,
                 clock: Callable[[], float] = time.monotonic,
                 rebind_on_exit: bool = os.name == "nt") -> None:
        """``process_tree``: how each worker's process is held (this platform's by default);
        ``clock``: the channel's, the one its pongs are timed by; ``rebind_on_exit``: any worker's
        exit rebinds the socket and replaces every worker, and a recycle is a rebind
        (Windows')."""
        self._count = count
        self._members = [_Member(GatewayWorkerSpec(f"gw-{n}"), self.restart_seconds)
                         for n in range(count)]
        #: Workers told to drain by a recycle, until they exit; never started again.
        self._retiring: list[_Member] = []
        self._recycling: Optional[asyncio.Task] = None
        #: When the watch last looked, and when it resumed after this process stalled.
        self._last_check: Optional[float] = None
        self._resumed_at = float("-inf")
        #: The recycle under way is a rebind.
        self._rebinding = False
        #: The backoff of a never-ready worker whose exit a rebind not yet begun absorbed: the
        #: rebind waits it out too (a failing slot never relaunches at once).
        self._absorbed_backoff = 0.0
        self._rebind_on_exit = rebind_on_exit
        #: Called when a rebind could not bind the address again (the server must exit).
        self.on_socket_lost: Callable[[BaseException], None] = lambda _exc: None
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

    @property
    def listener(self) -> "SharedListener":
        """The public socket the workers are started on now (a rebind replaces it)."""
        return self._listener

    @property
    def recycling(self) -> bool:
        """A recycle runs, or the workers it told to drain have not all exited."""
        return (self._recycling is not None and not self._recycling.done()) \
            or any(m.tree is not None for m in self._retiring)

    def pid_of(self, worker_id: str) -> int:
        """The running process of ``worker_id``; 0 when there is none."""
        member = next((m for m in self._members + self._retiring
                       if m.spec.worker_id == worker_id and m.tree is not None), None)
        return member.tree.pid if member is not None and member.tree is not None else 0

    def counts(self) -> dict[str, int]:
        """Workers by state: ``ready``, ``starting`` (not ready yet, or between runs) and
        ``draining`` (a recycle's old workers among them)."""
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
        counts["draining"] += sum(1 for m in self._retiring if m.tree is not None)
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
        # This process stalled (its own look came late): the pongs it has not read yet are no
        # worker's fault, so the silence counts from now on.
        if self._last_check is not None and now - self._last_check > self.fence_seconds / 2:
            _LOG.warning("the supervisor's loop stalled %.1fs: fencing counts from now",
                         now - self._last_check)
            self._resumed_at = now
        self._last_check = now
        connected = {worker_id: max(last, self._resumed_at)
                     for worker_id, last in self._channel.connected().items()}
        ready = self._channel.ready()
        self._check_retiring(connected, now)
        for member in self._members:
            worker_id = member.spec.worker_id
            if member.tree is None:
                if member.restart_at is not None and now >= member.restart_at \
                        and not self._draining and not self._held(worker_id):
                    self._launch(member, now)
                continue
            code = member.tree.poll()
            if code is not None:
                self._exited(member, code, now)
                continue
            if worker_id in ready and not member.was_ready:
                member.was_ready = True
                member.backoff = self.restart_seconds
            # Pings count once it is ready: until then (connecting, building its app, which a
            # slow machine spends seconds of its loop on) it has the whole connect window.
            last = connected.get(worker_id) if member.was_ready else None
            silent = (now - last > self.fence_seconds if last is not None
                      else now - member.started_at > self.connect_seconds)
            if silent and not member.fenced and not self._draining:
                member.fenced = True
                _LOG.warning("gateway worker %s has not answered for %.1fs: fenced",
                             worker_id, now - (last if last is not None else member.started_at))
                member.tree.kill()
                self._channel.forget(worker_id)

    def _launch(self, member: _Member, now: float) -> bool:
        """Start ``member``; a launch that fails is tried again after its backoff (doubling),
        never ending the watch."""
        try:
            self._spawn(member)
        except OSError as exc:
            member.restart_at = now + member.backoff
            _LOG.error("gateway worker %s could not be started (%s); trying again in %.1fs",
                       member.spec.worker_id, exc, member.backoff)
            member.backoff = min(member.backoff * 2, self.max_restart_seconds)
            return False
        return True

    def _check_retiring(self, connected: dict[str, float], now: float, *,
                        fence: bool = True) -> None:
        """A recycle's old workers: forgotten as each exits, killed when one goes silent."""
        for member in list(self._retiring):
            assert member.tree is not None
            code = member.tree.poll()
            if code is not None:
                # Its last frames (final metrics, then Bye) may still be unread: then its
                # stream's close forgets it, once they are; one that has said all is forgotten now.
                if self._channel.settled(member.spec.worker_id):
                    self._channel.forget(member.spec.worker_id)
                self._reap(member.tree)
                member.tree = None
                self._retiring.remove(member)
                continue
            last = connected.get(member.spec.worker_id)
            if fence and (last is None or now - last > self.fence_seconds) \
                    and not member.fenced:
                member.fenced = True
                _LOG.warning("gateway worker %s, draining, is silent: killed",
                             member.spec.worker_id)
                member.tree.kill()

    def _exited(self, member: _Member, code: int, now: float) -> None:
        """``member`` exited with ``code``: forget it, and start it again after its backoff
        (where a worker's exit rebinds the socket, every worker is replaced instead)."""
        self._channel.forget(member.spec.worker_id)
        reason = "fenced" if member.fenced else "exited"
        self._reap(member.tree)
        member.tree = None
        if self._draining:
            return
        if self._rebind_on_exit:
            self._rebind_after(member, code)
            return
        member.restart_at = now + member.backoff
        _LOG.warning("gateway worker %s %s (code %s); starting it again in %.1fs",
                     member.spec.worker_id, reason, code, member.backoff)
        member.backoff = min(member.backoff * 2, self.max_restart_seconds)
        if self._metrics is not None:
            self._metrics.restarted(reason)

    # --- recycling -----------------------------------------------------------------------------
    def begin_recycle(self, *, rebind: bool = False) -> "asyncio.Task[int]":
        """Start replacing every worker (in the background); its task answers how many were.

        Raises:
            RuntimeError: ``busy``: draining, or a recycle still runs.
        """
        if self._draining or self.recycling:
            raise RuntimeError("busy")
        return self._begin(rebind or self._rebind_on_exit)

    def _begin(self, rebind: bool, *, delay: float = 0.0,
               backoff: Optional[float] = None) -> "asyncio.Task[int]":
        task = asyncio.ensure_future(self._rebind(delay, backoff) if rebind else self._roll())
        self._recycling, self._rebinding = task, rebind
        task.add_done_callback(self._recycled)
        return task

    async def recycle(self, *, rebind: bool = False) -> int:
        """Replace every worker; how many were (fewer when a replacement was never ready).

        Raises:
            RuntimeError: ``busy``: draining, or a recycle still runs.
            OSError: a rebind could not bind the address again.
        """
        return await asyncio.shield(self.begin_recycle(rebind=rebind))

    def _recycled(self, task: "asyncio.Task[int]") -> None:
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None and not isinstance(exc, _SocketLost):
            _LOG.error("recycling the gateway workers failed: %r", exc)

    async def _roll(self) -> int:
        """One slot at a time: its replacement started under the other id (once no worker
        still drains under it: :meth:`begin_recycle` refuses while one does, and this holds
        whoever starts a roll), waited for until ``Ready``, then the old worker told to drain."""
        replaced = 0
        for index in range(len(self._members)):
            old = self._members[index]
            new = _Member(old.spec.alternate(self._count), self.restart_seconds)
            try:
                while self._held(new.spec.worker_id) and not self._draining:
                    await asyncio.sleep(self.watch_seconds)  # the watch reaps it, or fences it
                if self._draining:
                    break
                self._spawn(new)  # a launch that fails stops the recycle, the workers kept
                ready = await self._until_ready(new)
            except asyncio.CancelledError:
                self._abandon(new)
                raise
            if not ready:
                code = new.tree.poll() if new.tree is not None else None
                _LOG.warning("gateway worker %s did not become ready (code %s): the recycle "
                             "stops, %s kept", new.spec.worker_id, code, old.spec.worker_id)
                self._abandon(new)
                break
            new.was_ready = True
            self._members[index] = new
            self._retire(old)
            replaced += 1
            if self._metrics is not None:
                self._metrics.restarted("recycled")
        _LOG.info("gateway workers recycled: %d of %d", replaced, len(self._members))
        return replaced

    async def _until_ready(self, member: _Member) -> bool:
        """Whether ``member`` says ``Ready`` within :attr:`ready_seconds` (not when it exits
        or the fleet drains first)."""
        while not self._draining:
            if member.tree is None or member.tree.poll() is not None:
                return False  # looked at first: a Ready the channel still holds may be a dead one's
            if member.spec.worker_id in self._channel.ready():
                return True
            if self._clock() - member.started_at > self.ready_seconds:
                return False
            await asyncio.sleep(self.watch_seconds)
        return False

    def _abandon(self, member: _Member) -> None:
        """A replacement not taken: killed, forgotten and reaped."""
        if member.tree is not None:
            member.tree.kill()
            self._channel.forget(member.spec.worker_id)
            self._reap(member.tree)
            member.tree = None

    def _retire(self, member: _Member) -> None:
        """``member`` told to drain (killed when it never connected); watched until it
        exits, never started again."""
        member.restart_at = None
        if member.tree is None:
            return
        self._retiring.append(member)
        if member.spec.worker_id in self._channel.connected():
            self._channel.drain(member.spec.worker_id)
        else:
            member.fenced = True
            member.tree.kill()

    def _rebind_after(self, member: _Member, code: int) -> None:
        """A worker's exit where the shared socket may be lost with it: one rebind, however many
        follow."""
        if self._recycling is not None and not self._recycling.done() and self._rebinding:
            if not member.was_ready:  # it replaces this worker too, after its backoff
                self._absorbed_backoff = max(self._absorbed_backoff, member.backoff)
            return  # one rebind at a time
        # One that never said Ready backs off as a restart does: a worker that cannot start must
        # not make the supervisor bind and spawn in a loop.
        delay = 0.0 if member.was_ready else member.backoff
        _LOG.warning("gateway worker %s exited (code %s): the shared socket is bound again and "
                     "every worker replaced in %.1fs", member.spec.worker_id, code, delay)
        self._request_rebind(delay, min(member.backoff * 2, self.max_restart_seconds)
                             if not member.was_ready else self.restart_seconds)

    def _request_rebind(self, delay: float = 0.0, backoff: Optional[float] = None) -> None:
        """The one owner of the socket's renewal: a rebind under way already answers every
        request; anything else under way gives way to it."""
        if self._recycling is not None and not self._recycling.done():
            if self._rebinding:
                return
            self._recycling.cancel()
        self._begin(True, delay=delay, backoff=backoff)

    async def _rebind(self, delay: float = 0.0, backoff: Optional[float] = None) -> int:
        """Every worker told to drain, the socket closed and bound again on its address, then
        (after ``delay``) N new workers started on it, each under its slot's other id, with
        ``backoff`` as their next wait."""
        absorbed, self._absorbed_backoff = self._absorbed_backoff, 0.0
        if absorbed:
            delay = max(delay, absorbed)
            backoff = max(backoff or self.restart_seconds,
                          min(absorbed * 2, self.max_restart_seconds))
        old = self._members
        self._members = [_Member(m.spec.alternate(self._count), backoff or self.restart_seconds)
                         for m in old]
        for member in old:
            self._retire(member)
        try:
            self._listener = await self._listener.renew(within=self.rebind_seconds)
        except OSError as exc:
            self.on_socket_lost(exc)
            raise _SocketLost(str(exc)) from exc
        if delay > 0:
            await asyncio.sleep(delay)
        for member in self._members:
            if self._draining:
                break
            if self._held(member.spec.worker_id):
                member.restart_at = self._clock()  # once the one draining under its id is gone
                continue
            # The old workers are draining already: a launch that fails is tried again by the
            # watch after its backoff, so the gateway gets its workers back.
            if self._launch(member, self._clock()) and self._metrics is not None:
                self._metrics.restarted("rebound")
        return len(self._members)

    def _held(self, worker_id: str) -> bool:
        """Whether a worker told to drain still runs under ``worker_id`` (two rebinds back):
        its replacement waits for it rather than end what it still answers."""
        return any(m.spec.worker_id == worker_id and m.tree is not None for m in self._retiring)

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
        recycling, self._recycling = self._recycling, None
        if recycling is not None and not recycling.done():
            recycling.cancel()
            await asyncio.gather(recycling, return_exceptions=True)
        while True:
            for member in self._members:
                if member.tree is not None and member.tree.poll() is not None:
                    self._exited(member, member.tree.poll() or 0, self._clock())
            self._check_retiring({}, self._clock(), fence=False)
            if all(member.tree is None for member in self._members + self._retiring):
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
        for member in self._members + self._retiring:
            if member.tree is not None:
                member.tree.kill()
