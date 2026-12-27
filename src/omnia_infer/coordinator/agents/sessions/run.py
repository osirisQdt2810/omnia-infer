"""``RemoteRun``: one run of a replica on an agent process, as the coordinator's ``Replica`` holds
it: a process-tree-like handle (``ReplicaRun``) driven by the agent's events, in stream order."""

from __future__ import annotations

import asyncio
import contextlib
from typing import TYPE_CHECKING, Callable, ClassVar, Optional

from omnia_infer.core.contracts.admission.refusals import DevicesInUse, InsufficientMemory
from omnia_infer.core.contracts.agent.node import AgentLost, PortTaken, ReplicaStartFailed
from omnia_infer.core.contracts.agent.protocol import ReasonCode, UnloadCommand
from omnia_infer.core.contracts.agent.supervising import ReplicaRun

if TYPE_CHECKING:
    from omnia_infer.coordinator.agents.sessions.session import AgentSession
    from omnia_infer.core.contracts.agent.messages import LoadOrder
    from omnia_infer.core.contracts.agent.supervising import ReplicaTarget


class RemoteRun(ReplicaRun):
    """Run ``order.generation`` of ``order.replica_id`` on one agent session.

    :meth:`poll` is None until the run ends: 0 once its agent reports it stopped, 1 once it
    failed or vanished from a snapshot, :attr:`LOST` once its agent is lost. Stopping it sends
    one ``unload``; the agent's own escalation (terminate, then kill) does the rest.
    """

    #: :meth:`poll` once its agent is lost.
    LOST: ClassVar[int] = -1
    #: A failure's reason code -> the refusal it is raised as (anything else: a start failure).
    FAILURES: ClassVar[dict[ReasonCode, Callable[[str], Exception]]] = {
        ReasonCode.INSUFFICIENT_MEMORY: InsufficientMemory,
        ReasonCode.IN_USE_BY_ANOTHER_USER: DevicesInUse,
        ReasonCode.START_FAILED: ReplicaStartFailed,
        ReasonCode.UNKNOWN_REPLICA: ReplicaStartFailed,
        ReasonCode.INVALID_LAUNCH: ReplicaStartFailed,
        ReasonCode.PORT_IN_USE: PortTaken,
    }

    def __init__(self, session: "AgentSession", order: "LoadOrder",
                 target: Optional["ReplicaTarget"] = None) -> None:
        """``target``: where its requests go, on another machine; None: its loopback port."""
        super().__init__(order)
        self._session = session
        self.target = target
        self._code: Optional[int] = None
        self._failure: Optional[Exception] = None
        self._spawned = asyncio.Event()
        self._ready = asyncio.Event()
        self._ended = asyncio.Event()
        self._unload_sent = False

    @property
    def has_spawned(self) -> bool:
        return self._spawned.is_set()

    # --- fed by the session, in stream order ---------------------------------------------------
    def on_spawned(self, pid: int) -> None:
        if self._code is None:
            self.pid = pid
            self._spawned.set()

    def on_ready(self) -> None:
        if self._code is None:
            self._spawned.set()
            self._ready.set()

    def on_failed(self, reason_code: ReasonCode, detail: str) -> None:
        refusal = self.FAILURES.get(reason_code, ReplicaStartFailed)
        self._ended_with(1, refusal(detail or f"{self.order.replica_id} failed to start"))

    def on_stopped(self) -> None:
        """Its agent stopped it, and nothing of it is left."""
        self._ended_with(0, ReplicaStartFailed(
            f"{self.order.replica_id} was stopped while starting"))

    def on_ended(self) -> None:
        """A snapshot after it spawned no longer shows it: it exited by itself."""
        self._ended_with(1, ReplicaStartFailed(f"{self.order.replica_id} exited during startup"))

    def on_lost(self, reason: str) -> None:
        self._ended_with(self.LOST, AgentLost(
            f"agent {self._session.agent_id} was lost ({reason}) before "
            f"{self.order.replica_id} was ready"))

    def _ended_with(self, code: int, failure: Exception) -> None:
        if self._code is not None:
            return
        self._code, self._failure = code, failure
        self._ended.set()

    # --- the tree's surface --------------------------------------------------------------------
    def poll(self) -> Optional[int]:
        return self._code

    def terminate(self) -> None:
        """Send one ``unload``: nothing once it has ended, or was sent already."""
        if self._code is not None or self._unload_sent:
            return
        self._unload_sent = True
        self._session.send(unload=UnloadCommand(self.order.replica_id, self.order.generation,
                                                "stopped by the coordinator"))

    def kill(self) -> None:
        """The agent escalates by itself: the same ``unload``."""
        self.terminate()

    async def exited(self, within: float) -> bool:
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self._ended.wait(), within)
        return self._code is not None

    async def gone(self, within: float) -> bool:
        """Its agent reports a run stopped only once nothing of it is left."""
        return await self.exited(within)

    async def spawned(self) -> None:
        """Once its process exists. Raises its failure, or ``AgentLost``, if it ends first."""
        await self._reached(self._spawned)

    async def ready(self) -> None:
        """Once it serves. Raises its failure, or ``AgentLost``, if it ends first."""
        await self._reached(self._ready)

    async def _reached(self, step: asyncio.Event) -> None:
        if not step.is_set() and self._code is None:
            waits = [asyncio.ensure_future(step.wait()), asyncio.ensure_future(self._ended.wait())]
            try:
                await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for wait in waits:
                    wait.cancel()
        if step.is_set():
            return
        assert self._failure is not None
        raise self._failure
