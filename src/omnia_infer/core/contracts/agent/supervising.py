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
from typing import TYPE_CHECKING, Callable, Iterable, Mapping, Optional, Protocol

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


class ReplicaRun(Protocol):
    """One run of a replica: its process tree, on this machine (a ``ProcessTree`` satisfies the
    first half) or on an agent process (``RemoteRun``). A run on another machine also has a
    ``target`` (a :class:`ReplicaTarget`); any other's requests go to its loopback port."""

    @property
    def pid(self) -> int: ...

    def poll(self) -> Optional[int]: ...

    def terminate(self) -> None: ...

    def kill(self) -> None: ...

    async def exited(self, within: float) -> bool: ...

    async def gone(self, within: float) -> bool: ...

    async def spawned(self) -> None:
        """Once its process exists; raises as :meth:`ready` does."""
        ...

    async def ready(self) -> None:
        """Once it serves. Raises InsufficientMemory, DevicesInUse, ReplicaStartFailed, or
        AgentLost when its agent went away first."""
        ...


class ReplicaHost(Protocol):
    """Where a run of a replica is started: one agent process, as the coordinator holds it."""

    def start(self, order: LoadOrder, launch: Optional["WorkerLaunch"]) -> ReplicaRun:
        """Order the run (synchronous: it is queued, not awaited); its handle."""
        ...


class ReplicaProcess(Protocol):
    """One replica, as an agent supervises it (the serving layer's ``Worker`` satisfies it)."""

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

    async def load(self, device: "Device", *, offload: float = 0.0,
                   launched: Optional[Callable[[], None]] = None,
                   host: Optional[ReplicaHost] = None) -> None: ...

    async def unload(self, reason: str) -> None: ...


class SupervisingAgent(NodeAgent, abc.ABC):
    """Reports, finds, loads, unloads and marks the replica processes ``workers()`` lists; a
    subclass says where a load runs (:meth:`_host_for`) and what its devices are."""

    def __init__(self, workers: Callable[[], Iterable[ReplicaProcess]], agent_id: str) -> None:
        """``workers()`` lists every replica process it supervises, each time it is asked."""
        self._workers = workers
        self._agent_id = agent_id
        #: The ids marked draining (:meth:`drain`).
        self._draining: set[str] = set()

    @property
    def agent_id(self) -> str:
        return self._agent_id

    # --- reads -------------------------------------------------------------------------------
    def replicas(self) -> tuple[ReplicaReport, ...]:
        return tuple(self._report(worker) for worker in self._workers())

    def _report(self, worker: ReplicaProcess) -> ReplicaReport:
        running = worker.running
        if not running:
            state = ReplicaState.STOPPED
        elif worker.replica_id in self._draining:
            state = ReplicaState.DRAINING
        elif worker.loading:
            state = ReplicaState.STARTING
        else:
            state = ReplicaState.READY
        # A replica process that does not count its runs, or show its process, reports 0.
        return ReplicaReport(worker.replica_id, worker.model_id, state, device=worker.device,
                             offload=worker.offload if running else 0.0, port=worker.port,
                             idle_seconds=worker.idle_seconds(),
                             generation=getattr(worker, "generation", 0),
                             pid=getattr(worker, "pid", 0) if running else 0)

    def kv_runs(self) -> tuple[KvRun, ...]:
        """Every READY replica whose engine publishes KV events (its launch's ``kv_events``):
        what a :class:`~omnia_infer.agent.kv.relay.KvRelay` follows."""
        runs = []
        for worker in self._workers():
            source = getattr(worker.launch_spec, "kv_events", None)
            if source is not None and source.endpoint \
                    and self._report(worker).state is ReplicaState.READY:
                runs.append(KvRun(worker.replica_id, getattr(worker, "generation", 0),
                                  worker.model_id, source))
        return tuple(runs)

    def _find(self, replica_id: str) -> Optional[ReplicaProcess]:
        return next((w for w in self._workers() if w.replica_id == replica_id), None)

    # --- commands ----------------------------------------------------------------------------
    async def load(self, order: LoadOrder, *,
                   launched: Optional[Callable[[], None]] = None) -> ReplicaReport:
        worker = self._find(order.replica_id)
        if worker is None:
            raise UnknownReplica(f"no replica {order.replica_id!r} on agent {self.agent_id!r}")
        host = self._host_for(order)
        # Where it runs is passed only when it is elsewhere: an in-process replica starts itself.
        where = {"host": host} if host is not None else {}
        await worker.load(order.device, offload=order.offload, launched=launched, **where)
        return self._report(worker)

    async def unload(self, replica_id: str, reason: str) -> None:
        worker = self._find(replica_id)
        if worker is None:
            return
        await worker.unload(reason)
        self._draining.discard(replica_id)

    def drain(self, replica_id: str) -> None:
        self._draining.add(replica_id)

    def undrain(self, replica_id: str) -> None:
        self._draining.discard(replica_id)

    @abc.abstractmethod
    def _host_for(self, order: LoadOrder) -> Optional[ReplicaHost]:
        """Where ``order`` runs: None for a replica that starts itself, in this process.

        Raises:
            AgentLost: the agent holding its device is gone.
        """
