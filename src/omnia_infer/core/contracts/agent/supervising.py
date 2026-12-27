"""What every agent that supervises replica processes shares (Template Method): reports, finding a
replica, the commands, and the drain marks. ``LocalAgent`` supervises this machine's processes
in-process; ``RemoteAgent`` supervises the coordinator's handles on processes that agent
processes run, each through the :class:`ReplicaHost` its device lives on.

Holds: ``ReplicaTarget`` (where a run's requests go, when not straight to its loopback port),
``ReplicaRun`` (one run's process tree, wherever it lives), ``ReplicaHost`` (where a run is
started), ``ReplicaProcess`` (one replica, as an agent supervises it), ``SupervisingAgent``.
"""

from __future__ import annotations

import abc
import asyncio
import logging
from typing import TYPE_CHECKING, Callable, ClassVar, Iterable, Mapping, Optional, Protocol

from omnia_infer.core.contracts.agent.messages import (
    LoadOrder,
    ReplicaReport,
    ReplicaState,
)
from omnia_infer.core.contracts.agent.node import NodeAgent, UnknownReplica
from omnia_infer.core.contracts.kv.source import KvRun

if TYPE_CHECKING:
    import httpx

    from omnia_infer.core.contracts.engine.launch import WorkerLaunch
    from omnia_infer.core.devices import Device

_LOG = logging.getLogger(__name__)


class ReplicaTarget(Protocol):
    """Where one run's requests go when it is on another machine: its node agent's proxy, with
    the headers that name the run and carry the node's data token."""

    client: "httpx.AsyncClient"

    def url(self, path: str) -> str: ...

    def headers(self) -> Mapping[str, str]:
        """The bearer data token and ``X-Omnia-Replica``."""
        ...

    def reached(self) -> None:
        """An answer came back from the node."""
        ...

    def unreachable(self) -> None:
        """No connection to the node could be made."""
        ...


class ReplicaRun(abc.ABC):
    """One run of a replica: a process tree on this machine (``EngineProcess``) or on an agent
    process (``RemoteRun``). :meth:`end` stops either."""

    #: How long it may take to stop once asked to, and once it is killed.
    shutdown_grace_seconds: ClassVar[float] = 20.0
    kill_wait_seconds: ClassVar[float] = 5.0
    #: Its process tree's leader (on POSIX its group's id); 0 before there is one.
    pid: int = 0
    #: Where its requests go when it is on another machine; None: its loopback port.
    target: Optional[ReplicaTarget] = None

    def __init__(self, order: LoadOrder) -> None:
        self.order = order
        self._ending: Optional[asyncio.Future] = None

    @abc.abstractmethod
    def poll(self) -> Optional[int]:
        """None while it runs; else the code it ended with."""

    @abc.abstractmethod
    async def spawned(self) -> None:
        """Once its process exists; raises as :meth:`ready` does."""

    @abc.abstractmethod
    async def ready(self) -> None:
        """Once it serves. Raises InsufficientMemory, DevicesInUse, ReplicaStartFailed, or
        AgentLost when its agent went away first."""

    @abc.abstractmethod
    def terminate(self) -> None:
        """Ask it to stop."""

    @abc.abstractmethod
    def kill(self) -> None:
        """End it now."""

    @abc.abstractmethod
    async def exited(self, within: float) -> bool:
        """Whether it is over within ``within`` seconds."""

    @abc.abstractmethod
    async def gone(self, within: float) -> bool:
        """Whether nothing of it is left within ``within`` seconds, once it is over."""

    @property
    def ending(self) -> bool:
        """Whether it has been told to stop (:meth:`end`)."""
        return self._ending is not None

    async def end(self, reason: str) -> None:
        """Stop it; returns once nothing of it is left. Everyone who asks waits for the one end,
        which goes on when a caller gives up."""
        if self._ending is None:
            self._ending = asyncio.ensure_future(self._end(reason))
        await asyncio.shield(self._ending)

    async def _end(self, reason: str) -> None:
        try:
            self.terminate()
            _LOG.info("[%s] stopping (%s): %s", self.order.model, self.order.device.id, reason)
            if not await self.exited(within=self.shutdown_grace_seconds):
                self.kill()
                await self.exited(within=self.kill_wait_seconds)
            await self.gone(within=self.kill_wait_seconds)
        except asyncio.CancelledError:
            self.kill()
            raise


class ReplicaHost(Protocol):
    """Where a run of a replica is started: this machine, or one agent process."""

    def start(self, order: LoadOrder, launch: "WorkerLaunch") -> ReplicaRun:
        """Order the run (synchronous: nothing is awaited); its handle.

        Raises:
            PortTaken: its port is taken on this machine: nothing was started. (An agent
                process says so later, from :meth:`ReplicaRun.spawned`.)
            AgentLost: the agent process is gone.
        """
        ...


class ReplicaProcess(Protocol):
    """One replica, as an agent supervises it: the coordinator's handle on it, or, in an agent
    process, what an order became."""

    replica_id: str
    model_id: str
    port: int
    offload: float
    generation: int
    launch_spec: Optional["WorkerLaunch"]

    @property
    def running(self) -> bool: ...

    @property
    def device(self) -> Optional["Device"]: ...

    @property
    def loading(self) -> bool: ...

    @property
    def pid(self) -> int: ...

    def idle_seconds(self) -> float: ...

    async def load(self, host: ReplicaHost, device: "Device", *, offload: float = 0.0,
                   launched: Optional[Callable[[], None]] = None) -> None:
        """Run it on ``host``; returns once it serves. ``launched()``: once its process exists."""
        ...

    async def unload(self, reason: str) -> None: ...


class SupervisingAgent(NodeAgent, abc.ABC):
    """Reports, finds, loads, unloads and marks the replica processes ``processes()`` lists; a
    subclass says where a load runs (:meth:`_host_for`) and what its devices are."""

    def __init__(self, processes: Callable[[], Iterable[ReplicaProcess]], agent_id: str) -> None:
        """``processes()`` lists every replica process it supervises, each time it is asked."""
        self._processes = processes
        self._agent_id = agent_id
        #: The ids marked draining (:meth:`drain`).
        self._draining: set[str] = set()

    @property
    def agent_id(self) -> str:
        return self._agent_id

    # --- reads -------------------------------------------------------------------------------
    def replicas(self) -> tuple[ReplicaReport, ...]:
        return tuple(self._report(replica) for replica in self._processes())

    def _report(self, replica: ReplicaProcess) -> ReplicaReport:
        running = replica.running
        if not running:
            state = ReplicaState.STOPPED
        elif replica.replica_id in self._draining:
            state = ReplicaState.DRAINING
        elif replica.loading:
            state = ReplicaState.STARTING
        else:
            state = ReplicaState.READY
        # A replica process that does not count its runs, or show its process, reports 0.
        return ReplicaReport(replica.replica_id, replica.model_id, state, device=replica.device,
                             offload=replica.offload if running else 0.0, port=replica.port,
                             idle_seconds=replica.idle_seconds(),
                             generation=getattr(replica, "generation", 0),
                             pid=getattr(replica, "pid", 0) if running else 0)

    def kv_runs(self) -> tuple[KvRun, ...]:
        """Every READY replica whose engine publishes KV events (its launch's ``kv_events``):
        what a :class:`~omnia_infer.agent.kv.relay.KvRelay` follows."""
        runs = []
        for replica in self._processes():
            source = getattr(replica.launch_spec, "kv_events", None)
            if source is not None and source.endpoint \
                    and self._report(replica).state is ReplicaState.READY:
                runs.append(KvRun(replica.replica_id, getattr(replica, "generation", 0),
                                  replica.model_id, source))
        return tuple(runs)

    def _find(self, replica_id: str) -> Optional[ReplicaProcess]:
        return next((r for r in self._processes() if r.replica_id == replica_id), None)

    # --- commands ----------------------------------------------------------------------------
    async def load(self, order: LoadOrder, *,
                   launched: Optional[Callable[[], None]] = None) -> ReplicaReport:
        replica = self._find(order.replica_id)
        if replica is None:
            raise UnknownReplica(f"no replica {order.replica_id!r} on agent {self.agent_id!r}")
        await replica.load(self._host_for(order), order.device, offload=order.offload,
                          launched=launched)
        return self._report(replica)

    async def unload(self, replica_id: str, reason: str) -> None:
        replica = self._find(replica_id)
        if replica is None:
            return
        await replica.unload(reason)
        self._draining.discard(replica_id)

    def drain(self, replica_id: str) -> None:
        self._draining.add(replica_id)

    def undrain(self, replica_id: str) -> None:
        self._draining.discard(replica_id)

    @abc.abstractmethod
    def _host_for(self, order: LoadOrder) -> ReplicaHost:
        """Where ``order`` runs.

        Raises:
            AgentLost: the agent holding its device is gone.
        """
