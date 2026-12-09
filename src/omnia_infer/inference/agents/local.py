"""``LocalAgent``: this whole machine as one in-process node agent (§5.5, phase 1).

It owns the machine's device probes (and sets their ``exclusive`` flags), reports their
devices with each one's eligibility, and starts, stops and marks the replica processes on it.
It supervises those through the :class:`ReplicaProcess` protocol, which the serving layer's
``Worker`` satisfies; it never imports serving. Reads are live in-process: one inventory is one
probe read, as placement always made.

Its engines' load is pulled on demand: each ready replica's ``gauges`` path is fetched on
loopback and read into one shape (D12). Nothing in the gateway renders it yet.

Holds: ``ReplicaProcess``, ``LocalAgent``.
"""

from __future__ import annotations

import asyncio
from typing import (
    TYPE_CHECKING,
    Callable,
    ClassVar,
    Iterable,
    MutableMapping,
    Optional,
    Protocol,
)

import httpx

from omnia_infer.inference.agents.messages import (
    DeviceReport,
    LoadOrder,
    LoadSnapshot,
    ReplicaLoad,
    ReplicaReport,
    ReplicaState,
    SliceReport,
)
from omnia_infer.inference.agents.node import NodeAgent, UnknownReplica
from omnia_infer.inference.engines.gauges import EngineLoad

if TYPE_CHECKING:
    from omnia_infer.devices import Device, DeviceProbe
    from omnia_infer.inference.engines.launch import WorkerLaunch


class ReplicaProcess(Protocol):
    """One replica process on this machine, as the agent supervises it."""

    replica_id: str
    model_id: str
    port: int
    offload: float
    launch_spec: Optional["WorkerLaunch"]

    @property
    def running(self) -> bool: ...

    @property
    def device(self) -> Optional["Device"]: ...

    @property
    def loading(self) -> bool: ...

    def idle_seconds(self) -> float: ...

    async def load(self, device: "Device", *, offload: float = 0.0,
                   launched: Optional[Callable[[], None]] = None) -> None: ...

    async def unload(self, reason: str) -> None: ...


class LocalAgent(NodeAgent):
    """The whole machine, in this process."""

    #: How long one engine's gauges may take to answer before its load counts as unknown.
    scrape_timeout_seconds: ClassVar[float] = 2.0

    def __init__(self, probes: MutableMapping[str, "DeviceProbe"], *, exclusive: bool = False,
                 user_exclusive: bool = True,
                 workers: Callable[[], Iterable[ReplicaProcess]] = tuple,
                 agent_id: str = "local") -> None:
        """Keeps ``probes`` by reference (one slice each) and sets each probe's ``exclusive``
        (its busy signals waived) and ``user_exclusive`` (``[devices] exclusive``).
        ``workers()`` lists every replica process on this machine, each time it is asked."""
        self._probes = probes
        for probe in probes.values():
            probe.exclusive = exclusive
            probe.user_exclusive = user_exclusive
        self._workers = workers
        self._agent_id = agent_id
        #: The ids marked draining (:meth:`drain`); the only state the agent keeps.
        self._draining: set[str] = set()

    @property
    def agent_id(self) -> str:
        return self._agent_id

    # --- reads -------------------------------------------------------------------------------
    def slices(self) -> tuple[str, ...]:
        return tuple(self._probes)

    def inventory(self, slice_name: str) -> SliceReport:
        probe = self._probes[slice_name]
        return SliceReport(slice_name, tuple(DeviceReport(d, probe.eligibility(d))
                                             for d in probe.effective_devices()))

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
        return ReplicaReport(worker.replica_id, worker.model_id, state, device=worker.device,
                             offload=worker.offload if running else 0.0, port=worker.port,
                             idle_seconds=worker.idle_seconds())

    def _find(self, replica_id: str) -> Optional[ReplicaProcess]:
        return next((w for w in self._workers() if w.replica_id == replica_id), None)

    # --- commands ----------------------------------------------------------------------------
    async def load(self, order: LoadOrder, *,
                   launched: Optional[Callable[[], None]] = None) -> ReplicaReport:
        worker = self._find(order.replica_id)
        if worker is None:
            raise UnknownReplica(f"no replica {order.replica_id!r} on agent {self.agent_id!r}")
        await worker.load(order.device, offload=order.offload, launched=launched)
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

    # --- engine load -------------------------------------------------------------------------
    async def engine_load(self) -> LoadSnapshot:
        """Every running replica's engine load: a ready one's read from its gauges, any other
        (still starting, or draining) unknown."""
        reports = [(w, self._report(w)) for w in self._workers()]
        ready = [w for w, r in reports if r.state is ReplicaState.READY]
        async with httpx.AsyncClient(timeout=self.scrape_timeout_seconds) as client:
            read = await asyncio.gather(*(self._scrape(client, w) for w in ready))
        loads = dict(zip((w.replica_id for w in ready), read, strict=True))
        return LoadSnapshot(self.agent_id, tuple(
            ReplicaLoad(r.replica_id, r.model, loads.get(r.replica_id, EngineLoad()))
            for _w, r in reports if r.running))

    @staticmethod
    async def _scrape(client: httpx.AsyncClient, worker: ReplicaProcess) -> EngineLoad:
        """One replica's gauges, read; unknown when it publishes none, or does not answer
        200 in time."""
        gauges = getattr(worker.launch_spec, "gauges", None)
        if gauges is None or not gauges.path:
            return EngineLoad()
        try:
            response = await client.get(f"http://127.0.0.1:{worker.port}{gauges.path}")
        except httpx.HTTPError:
            return EngineLoad()
        if response.status_code != 200:
            return EngineLoad()
        return gauges.read(response.content)

