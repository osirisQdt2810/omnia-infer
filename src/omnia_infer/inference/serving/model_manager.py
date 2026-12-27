"""``ModelManager``: every model registered to run here, each in a mode (a ``ModelRef``) — one
model may run on the CPU and on the GPU at once, each its own pool. It forwards a request to
the right pool, and shares devices between them through one ``Placement`` per slice.

It is the coordinator over one node agent (§5.1, phase 1): it reads devices and running
replicas only through its ``NodeAgent`` (a ``LocalAgent`` owning this machine's probes and the
pools' workers), and orders every cold load, eviction and drain through it. A request to a
running replica goes straight to it, as before (§5.3). With agent processes (phase 2) its
agent comes from ``agent_factory`` (a ``RemoteAgent`` over every agent of this host), and when
one is lost :meth:`ModelManager.revive` starts its replicas again elsewhere at once. Its agent
says which devices may take each model (``NodeAgent.accepts``: another machine's only when it
holds the model's engine and weights), and an offload is bounded by its own machine's RAM.
While an agent drains (told to stop, 1.0) its watch (:meth:`ModelManager.start_retiring`, every
:attr:`ModelManager.retire_seconds`) retires the replicas on its devices, each pool starting
one elsewhere and unloading them once idle, so the agent can exit with no request failed.

Registered is not running: a pool starts its replica when a request needs it, and the idle
reaper (or placement, making room) unloads it again. Its pools' engines' KV events reach their
routers through its :class:`~omnia_infer.inference.serving.kv_feed.KvFeed` (D25).

Holds: ``Occupancy`` (one pool's load, as the gateway counts it), ``ModelManager``.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import logging
from typing import TYPE_CHECKING, AsyncIterator, Callable, Iterator, Mapping, Optional

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.core.telemetry import MetricRegistry
from omnia_infer.inference.agents.kv_relay import KvRelay
from omnia_infer.inference.agents.local.in_process import LocalAgent
from omnia_infer.inference.agents.node import NodeAgent
from omnia_infer.inference.serving.kv_feed import KvFeed
from omnia_infer.inference.serving.metrics import ServingMetrics
from omnia_infer.inference.serving.publisher import RoutePublisher
from omnia_infer.inference.serving.scheduling.agent_views import (
    PoolDrain,
    ReplicaView,
    SliceView,
)
from omnia_infer.inference.serving.scheduling.placement import Placement, Resident

if TYPE_CHECKING:
    from omnia_infer.devices import Device, DeviceProbe
    from omnia_infer.inference.serving.replicas.fairness import Flow
    from omnia_infer.inference.serving.replicas.pool import Admission, Place, WorkerPool
    from omnia_infer.inference.serving.replicas.worker import Worker
    from omnia_infer.inference.serving.routing.request import RouteRequest
    from omnia_infer.inference.serving.scheduling.placement import Seat

_LOG = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class Occupancy:
    """One registered pool's load right now, as the gateway counts it (D11)."""

    ref: ModelRef
    in_flight: int
    #: Queued for a slot, waiting for its start, or held at a draining pool's door.
    waiting: int
    #: Replicas serving, and replicas still being placed or loaded.
    running: int
    starting: int


class _Entry:
    __slots__ = ("ref", "kind", "pool", "probe_name", "engine_name")

    def __init__(self, ref: ModelRef, kind: str, pool: "WorkerPool", probe_name: str,
                engine_name: str) -> None:
        self.ref = ref
        self.kind = kind
        self.pool = pool
        self.probe_name = probe_name
        self.engine_name = engine_name

    @property
    def on_gpu(self) -> bool:
        return self.ref.mode is Mode.GPU


class ModelManager:
    #: How often a draining agent's replicas are looked at (:meth:`start_retiring`).
    retire_seconds = 0.5

    def __init__(self, probes: Mapping[str, "DeviceProbe"], *, max_gpus: int = 1,
                max_offload: float = 0.25, load_wait_seconds: float = 300.0,
                exclusive: bool = False, user_exclusive: bool = True,
                metrics: Optional[ServingMetrics] = None,
                agent_factory: Optional[
                    Callable[[Callable[[], Iterator["Worker"]]], NodeAgent]] = None) -> None:
        """``exclusive`` waives the busy signals (a probe's own ``exclusive``);
        ``user_exclusive`` is ``[devices] exclusive``: no new model on another user's GPU.
        ``max_gpus``/``max_offload``: ``[devices]``, for every probe's :class:`Placement`;
        ``load_wait_seconds``: ``[queue]``, how long a request waits for its model to load;
        ``metrics``: what every placement and pool records into, and renders
        :meth:`occupancy` (a registry nobody renders when None). ``agent_factory(workers)``:
        the agent to coordinate, given what lists every registered pool's workers (None: this
        machine, in process)."""
        self.probes = dict(probes)
        self._entries: dict[ModelRef, _Entry] = {}
        #: This machine as the one node agent: it holds ``probes`` by reference (one slice
        #: each), sets their flags, and supervises every registered pool's workers; or the
        #: agent ``agent_factory`` builds over those workers.
        self.agent: NodeAgent = (
            agent_factory(self._workers) if agent_factory is not None
            else LocalAgent(self.probes, exclusive=exclusive, user_exclusive=user_exclusive,
                            workers=self._workers))
        #: The route table (D20): every registered pool's row, built live; what each pool
        #: chooses over, and what ``Watch`` serves.
        self.routes = RoutePublisher(self._entries, loads=self.agent.last_loads)
        self.load_wait_seconds = load_wait_seconds
        self._metrics = metrics if metrics is not None else ServingMetrics(MetricRegistry())
        self._placements = {name: Placement(SliceView(self.agent, name), max_gpus=max_gpus,
                                            max_offload=max_offload,
                                            host_ram_free=self._host_ram_free,
                                            metrics=self._metrics, probe_name=name,
                                            agent=self.agent)
                           for name in self.agent.slices()}
        self._metrics.track(self.occupancy)
        #: Its engines' KV events, applied to its pools' routers (D25): fed in process by
        #: :meth:`start_kv` (this machine's agent), or by the agents' control listeners.
        self.kv_feed = KvFeed(self._pools, self._metrics.kv(self._kv_sizes))
        self._kv_relay: Optional[asyncio.Task] = None
        self._retiring: Optional[asyncio.Task] = None

    def _host_ram_free(self, device: "Device") -> Optional[int]:
        """System RAM free right now on ``device``'s machine, as its agent reports it; None
        when there is none."""
        return self.agent.host_ram_free(device)

    def _pools(self) -> list["WorkerPool"]:
        return [entry.pool for entry in self._entries.values()]

    def _kv_sizes(self) -> list[tuple[str, int]]:
        return self.kv_feed.sizes()

    def start_kv(self) -> None:
        """Relay this machine's engines' KV events into the routers, in process: only for this
        machine's own agent (agent processes relay their own, over the control listener)."""
        if self._kv_relay is None and isinstance(self.agent, LocalAgent):
            relay = KvRelay(self.agent.kv_runs, self.kv_feed.publish,
                            agent_id=self.agent.agent_id)
            self._kv_relay = asyncio.ensure_future(relay.run())

    async def stop_kv(self) -> None:
        if self._kv_relay is not None:
            self._kv_relay.cancel()
            await asyncio.gather(self._kv_relay, return_exceptions=True)
            self._kv_relay = None

    def start_retiring(self) -> None:
        """Watch for draining agents (agent processes only; nothing in one process)."""
        if self._retiring is None and not isinstance(self.agent, LocalAgent):
            self._retiring = asyncio.ensure_future(self._retire_watch())

    async def _retire_watch(self) -> None:
        while True:
            await asyncio.sleep(self.retire_seconds)
            self.retire()

    def retire(self) -> int:
        """One look: every pool's replicas on a draining agent's devices retired (one more
        started elsewhere, best effort; each unloaded once idle). How many were retired."""
        devices = self.agent.draining()
        return sum(e.pool.retire(devices, self._spare_for(e, retiring=True))
                   for e in self._entries.values() if e.probe_name in self._placements)

    def _workers(self) -> Iterator["Worker"]:
        """Every worker of every registered pool: the replica processes the agent supervises."""
        for entry in self._entries.values():
            yield from entry.pool.workers

    # --- registration ------------------------------------------------------------------------
    def register(self, ref: ModelRef, kind: str, pool: "WorkerPool", probe_name: str,
                engine_name: str) -> None:
        placement = self._placements.get(probe_name)
        if placement is not None:
            pool.watch(placement.notify)
        pool.load_wait_seconds = self.load_wait_seconds
        pool.meter = self._metrics.for_ref(ref)
        pool.ref = ref
        pool.route_source = self.routes
        pool.watch(self.routes.notify)
        self._entries[ref] = _Entry(ref, kind, pool, probe_name, engine_name)
        self.routes.notify()

    def registered(self, ref: ModelRef) -> bool:
        return ref in self._entries

    def unregister(self, ref: ModelRef) -> Optional["WorkerPool"]:
        entry = self._entries.pop(ref, None)
        self.routes.notify()
        return entry.pool if entry is not None else None

    def unregister_all(self, model_id: str) -> list["WorkerPool"]:
        """Every mode of ``model_id``, unregistered; their pools (still to be stopped)."""
        refs = [ref for ref in self._entries if ref.id == model_id]
        pools = [self._entries.pop(ref).pool for ref in refs]
        self.routes.notify()
        return pools

    def engines_in_use(self) -> frozenset[str]:
        """Every engine a registered pool uses — catalog-tracked or a hand config alike
        (``EngineService.remove_env()``'s own check, so it never deletes an env a worker may
        still need, install record or not)."""
        return frozenset(e.engine_name for e in self._entries.values())

    # --- what runs where ---------------------------------------------------------------------
    def loaded_modes(self, model_id: str) -> tuple[str, ...]:
        """The modes ``model_id`` runs in right now, ``cpu`` before ``gpu``."""
        return tuple(mode.value for mode in Mode
                    if (entry := self._entries.get(ModelRef(model_id, mode))) is not None
                    and entry.pool.running())

    def seat_of(self, ref: ModelRef) -> tuple[str, float]:
        """Where ``ref`` runs and the share of its weights in system RAM: ``("", 0.0)`` while
        it is not running."""
        entry = self._entries.get(ref)
        worker = next((w for w in entry.pool.workers if w.running), None) if entry else None
        if worker is None or worker.device is None:
            return "", 0.0
        return worker.device.id, worker.offload

    # --- traffic -----------------------------------------------------------------------------
    async def forward(self, ref: ModelRef, method: str, path: str, body: bytes,
                      headers: dict, *, flow: Optional["Flow"] = None):
        """``(response, worker)``; the replica is started first if it is not running.
        ``flow``: who it is for (tenancy: its pool's rooms are fair).

        Raises:
            KeyError: ``ref`` is not registered.
        """
        entry = self._entries[ref]
        return await entry.pool.forward(self._place_for(entry), method, path, body, headers,
                                        spare=self._spare_for(entry), flow=flow)

    @contextlib.asynccontextmanager
    async def admitted(self, ref: ModelRef, request: Optional["RouteRequest"],
                       flow: Optional["Flow"]) -> AsyncIterator["Admission"]:
        """One request for ``ref`` admitted to a replica (started first if none runs), its
        slot held while the context lasts; the pool told it may be idle once it ends. What a
        gateway worker process's request is admitted through (0.18): it sends the request
        itself.

        Raises:
            KeyError: ``ref`` is not registered.
        """
        entry = self._entries[ref]
        try:
            async with entry.pool.admitted(self._place_for(entry), self._spare_for(entry),
                                           request, flow) as admission:
                yield admission
        finally:
            entry.pool.changed()

    def pool(self, ref: ModelRef) -> "WorkerPool":
        """``ref``'s pool.

        Raises:
            KeyError: ``ref`` is not registered.
        """
        return self._entries[ref].pool

    def _place_for(self, entry: _Entry) -> "Place":
        placement = self._placements[entry.probe_name]

        async def place() -> "Seat":
            # Asked only when a replica starts, so a running one is never refused for its card.
            return await placement.place(entry.pool.required_mib,
                                         lambda: self._residents(entry), computes=entry.on_gpu,
                                         offloadable=entry.pool.offloadable,
                                         accepts=self._accepts(entry))

        return place

    def _spare_for(self, entry: _Entry, *, retiring: bool = False) -> Optional["Place"]:
        """One more replica beside the running ones (its own GPUs count as held, nothing is
        unloaded for it); None off the GPU, or for a pool that does not scale out unless it
        stands in for a ``retiring`` one."""
        if not (entry.on_gpu and (retiring or entry.pool.max_replicas > 1)):
            return None
        placement = self._placements[entry.probe_name]

        async def spare() -> "Seat":
            return await placement.place_spare(entry.pool.required_mib,
                                               lambda: self._residents(entry, own=True),
                                               accepts=self._accepts(entry))

        return spare

    def _accepts(self, entry: _Entry):
        """Which devices may take ``entry``'s model, as its agent says (None: any)."""
        return self.agent.accepts(entry.engine_name, entry.ref.id, entry.ref.mode.value)

    def revive(self) -> int:
        """Start again, at once, every replica whose run ended by itself (its agent was lost):
        each pool places it as any cold start (:meth:`WorkerPool.revive`). Returns how many
        starts were begun."""
        return sum(e.pool.revive(self._place_for(e), self._spare_for(e))
                   for e in self._entries.values() if e.probe_name in self._placements)

    def _residents(self, entry: _Entry, *, own: bool = False) -> list[Resident]:
        """Every running replica on ``entry``'s probe's devices: of the other models, and with
        ``own`` of ``entry``'s too; each as the agent reports it, unloaded and drained through
        the agent."""
        reports = {r.replica_id: r for r in self.agent.replicas() if r.running}
        return [Resident(str(e.ref), ReplicaView(self.agent, worker.replica_id,
                                                 reports[worker.replica_id]),
                         e.pool.on_device_mib(worker),
                         PoolDrain(e.pool, self.agent, worker.replica_id))
               for e in self._entries.values()
               if (own or e is not entry) and e.probe_name == entry.probe_name
               for worker in e.pool.workers if worker.replica_id in reports]

    # --- lifecycle / status --------------------------------------------------------------------
    def status(self) -> list[dict]:
        """One row per registered model and mode: kind, mode, whether it runs, where, its
        offload, idle seconds, requests in flight, and each replica (its device, port, load
        and masked argv)."""
        rows = []
        for entry in self._entries.values():
            device, offload = self.seat_of(entry.ref)
            replicas = entry.pool.status()["replicas"]
            rows.append({"model": entry.ref.id, "kind": entry.kind, "mode": entry.ref.mode.value,
                        "running": entry.pool.running(), "device": device or None,
                        "offload": offload,
                        "idle_seconds": replicas[0]["idle_seconds"] if replicas else 0.0,
                        "in_flight": entry.pool.in_flight(), "replicas": replicas})
        return rows

    def occupancy(self) -> list[Occupancy]:
        """Every registered pool's load right now (``/metrics`` reads it at each scrape, on the
        event loop, where the pools live)."""
        rows = []
        for entry in self._entries.values():
            workers = entry.pool.workers
            rows.append(Occupancy(entry.ref, entry.pool.in_flight(), entry.pool.waiting(),
                                  sum(1 for w in workers if w.running and not w.starting),
                                  sum(1 for w in workers if w.starting)))
        return rows

    def pools(self) -> list[tuple["WorkerPool", bool]]:
        return [(e.pool, e.on_gpu) for e in self._entries.values()]

    async def stop_all(self, reason: str, *, device: Optional[str] = None) -> list[str]:
        """Stop every model (on ``device``, ``cpu`` or ``gpu``, alone when given); the ids of
        those that were running."""
        entries = [e for e in self._entries.values()
                   if device is None or e.ref.mode.value == device]
        results = await asyncio.gather(*(e.pool.stop_all(reason) for e in entries),
                                       return_exceptions=True)
        stopped = []
        for entry, result in zip(entries, results, strict=True):
            if isinstance(result, BaseException):
                _LOG.warning("[%s] stop failed: %r", entry.ref, result)
            elif result:
                stopped.append(entry.ref.id)
        return stopped

    async def shutdown(self, reason: str = "gateway shutting down") -> None:
        if self._retiring is not None:
            self._retiring.cancel()
            await asyncio.gather(self._retiring, return_exceptions=True)
            self._retiring = None
        await self.stop_kv()
        await self.stop_all(reason)

