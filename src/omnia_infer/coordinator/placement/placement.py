"""``Placement``: which GPU a new replica starts on, and the turn the loads waiting for one take.

Models are PACKED onto the GPUs this server holds (those its running replicas sit on): many
models share one while its memory fits. ``[devices] max_gpus`` (X, default 1) caps how many GPUs
are held at once. A model needing M MiB goes, in this order:

    a. onto a held GPU with room for M — the one it leaves fullest (best fit);
    b. onto a new, free GPU, while fewer than X are held;
    c. onto a held GPU once the least recently used IDLE models there are unloaded;
    d. onto a held GPU (or, under X, a free one) with part of its weights in system RAM — only an
       engine that can (``offloadable``), only up to ``max_offload`` of the weights, and only
       while the RAM has room for that part;
    e. otherwise it waits. The least recently used models whose going makes room are DRAINED:
       their requests in flight finish, new ones wait at their door; once they are idle they
       are unloaded (step c), and the load goes ahead. The wait is woken by a change (a request
       ending, a model unloading), never by polling; ``[queue] load_wait_seconds`` bounds it.

Scale-out (:meth:`Placement.place_spare`): one more replica of a model already running takes
only a new, free GPU, while fewer than X are held (its own replicas' GPUs count); it never
unloads, drains or offloads anything, and when there is no such GPU it is refused at once.

Nothing in flight is ever interrupted to make room. Loads take their turn first come, first
served, so a steady stream of requests to one model cannot starve another's load. With
``[devices] exclusive`` (the probe's ``user_exclusive``) a GPU another user computes on is never
chosen: ``DevicesInUse`` when every GPU is, or when every GPU held is and no other may be taken.
A model never spans GPUs.

A model that computes on the CPU (``computes`` False) only takes a place: any device will do,
at once (the one its residents hold first, else the highest index).

Across machines (0.14) ``max_gpus`` caps the GPUs held on every node together (D19), and a load
sees only the devices ``accepts`` lets it (a node's only when it holds the model's engine and
weights); its offload is bounded by the RAM of its seat's own machine.

This is the coordinator's side of the node-agent seam (§6.3): it reads devices through
``SliceDevices`` (a :class:`~omnia_infer.coordinator.placement.agent_views.SliceView` of
an agent's inventory; a ``DeviceProbe`` read directly works too), residents as ``Occupant``s,
and the seat it hands out carries the agent that starts the replica (:meth:`Seat.take`).

Holds: ``EngineBusy``, ``Drainable``, ``SliceDevices``, ``Occupant``, ``Resident``, ``Seat``,
``Placement``.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import math
import sys
import time
from typing import TYPE_CHECKING, Callable, Optional, Protocol, Sequence

from omnia_infer.coordinator.metrics import ServingMetrics
from omnia_infer.core.contracts.admission.refusals import DevicesInUse
from omnia_infer.core.contracts.agent.messages import LoadOrder
from omnia_infer.core.contracts.routing.source import EnsureRefused
from omnia_infer.core.telemetry import MetricRegistry

if TYPE_CHECKING:
    from omnia_infer.coordinator.replicas.replica import Worker
    from omnia_infer.core.contracts.agent.node import NodeAgent
    from omnia_infer.core.devices import Device, Eligibility

_LOG = logging.getLogger(__name__)


class EngineBusy(EnsureRefused):
    """No device can take it, and nothing of this server's own could make room: a thing to
    wait out (503), not a bug to report. The gateway knows it as ``EnsureRefused``."""


class Drainable(Protocol):
    """A resident's pool, as placement sees it."""

    def busy(self) -> int: ...

    def drain(self) -> None: ...

    def undrain(self) -> None: ...


class SliceDevices(Protocol):
    """The devices placement chooses from, and whether a new model may start on each: an
    agent's slice (``SliceView``), or a ``DeviceProbe`` read directly."""

    def effective_devices(self) -> list["Device"]: ...

    def eligibility(self, device: "Device") -> "Eligibility": ...


class Occupant(Protocol):
    """A resident's replica, as placement sees it: a ``ReplicaView`` of an agent's report (a
    ``Worker`` or a test's fake does as well)."""

    @property
    def device(self) -> Optional["Device"]: ...

    @property
    def running(self) -> bool: ...

    def idle_seconds(self) -> float: ...

    async def unload(self, reason: str) -> None: ...


@dataclasses.dataclass(frozen=True)
class Resident:
    """One running replica on this placement's devices (the one being placed excluded)."""

    name: str
    worker: Occupant
    #: What it holds of its device: its need, less the share it offloads.
    required_mib: int
    pool: Drainable

    @property
    def idle(self) -> bool:
        return self.pool.busy() == 0


class Seat:
    """Where a replica is to start: a device, and the share of its weights kept in system RAM.

    A seat on a GPU holds placement's turn until :meth:`release` (the replica's process has
    started, or its start failed): the next load then sees it on its device. A seat carries the
    agent whose device it is (§2: "seat = an agent, a device, an offload")."""

    def __init__(self, device: "Device", offload: float = 0.0,
                release: Optional[Callable[[], None]] = None,
                agent: Optional["NodeAgent"] = None) -> None:
        self.device = device
        self.offload = offload
        self.agent = agent
        self._release = release

    async def take(self, worker: "Worker") -> None:
        """Start ``worker`` here: ordered through the seat's agent (every seat the coordinator
        hands out), else in place (a seat made by hand). Once its process has started, the
        turn is released."""
        if self.agent is None:
            await worker.load(self.device, offload=self.offload, launched=self.release)
            return
        await self.agent.load(LoadOrder(worker.replica_id, self.device, self.offload),
                              launched=self.release)

    def release(self) -> None:
        release, self._release = self._release, None
        if release is not None:
            release()


class Placement:
    def __init__(self, devices: SliceDevices, *, max_gpus: int = 1, max_offload: float = 0.25,
                host_ram_free: Optional[Callable[["Device"], Optional[int]]] = None,
                metrics: Optional[ServingMetrics] = None, probe_name: str = "",
                agent: Optional["NodeAgent"] = None) -> None:
        """``devices``: what it chooses from, read again at each step. ``host_ram_free(device)``:
        the system RAM free right now in MiB on ``device``'s machine, None when it cannot be
        read (then it never stops an offload). ``metrics``: where each seat found is counted,
        by its step and as ``probe_name``'s (a registry nobody renders when None). ``agent``:
        the one that starts a replica on each seat handed out (None: the replica starts
        itself, in place)."""
        self.devices = devices
        self.agent = agent
        self._metrics = metrics if metrics is not None else ServingMetrics(MetricRegistry())
        self._probe_name = probe_name
        self.max_gpus = max_gpus
        self.max_offload = max_offload
        self._host_ram_free = host_ram_free or (lambda _device: None)
        self._turn = asyncio.Lock()
        self._changed = asyncio.Event()

    def notify(self) -> None:
        """A resident may have become idle, or unloaded: every waiting load looks again."""
        self._changed.set()
        self._changed = asyncio.Event()

    def _devices(self, accepts: Optional[Callable[["Device"], bool]]) -> list["Device"]:
        """The devices now, those ``accepts`` lets the load have (all for None)."""
        devices = self.devices.effective_devices()
        return devices if accepts is None else [d for d in devices if accepts(d)]

    async def place(self, need_mib: int, residents: Callable[[], Sequence[Resident]], *,
                   computes: bool = True, offloadable: bool = False,
                   accepts: Optional[Callable[["Device"], bool]] = None) -> Seat:
        """A seat for a new replica needing ``need_mib``; ``residents()`` lists, each time it is
        asked, every running replica already on this probe's devices; ``accepts(device)``: may
        it take that device (None: any).

        Raises:
            EngineBusy: no device can take it, and nothing of this server's own holds enough to
                make room by going.
            DevicesInUse: every device is another user's (or every one held is, and no other
                may be taken).
        """
        began = time.perf_counter()
        if not computes:
            # ponytail: CPU memory unbounded -- add [serving] max_loaded_cpu when a user hits it
            held = [r.worker.device.id for r in residents()
                    if r.worker.running and r.worker.device is not None]
            devices = {d.id: d for d in self._devices(accepts)}
            # Any device will do, someone else's busy one included: the one held first, else
            # the highest index.
            chosen = ([devices[i] for i in held if i in devices]
                      or sorted(devices.values(), key=lambda d: -d.index))
            if not chosen:
                raise EngineBusy("there is no device to hold its place")
            self._metrics.placed(self._probe_name, "cpu", time.perf_counter() - began)
            return Seat(chosen[0], agent=self.agent)
        await self._turn.acquire()
        try:
            device, offload, step = await self._find(need_mib, residents, offloadable, accepts)
        except BaseException:
            self._turn.release()
            raise
        self._metrics.placed(self._probe_name, step, time.perf_counter() - began)
        return Seat(device, offload, self._turn.release, self.agent)

    async def place_spare(self, need_mib: int, residents: Callable[[], Sequence[Resident]], *,
                          accepts: Optional[Callable[["Device"], bool]] = None) -> Seat:
        """A seat for one more replica of a running model: only a free GPU this server does not
        hold yet, while fewer than ``max_gpus`` are held (``residents()`` includes the model's
        own replicas); never unloads, drains or offloads. Takes the turn like :meth:`place`;
        counted as the step ``scale_out``.

        Raises:
            EngineBusy: there is no such GPU.
            DevicesInUse: every device is another user's.
        """
        began = time.perf_counter()
        await self._turn.acquire()
        try:
            devices = self._devices(accepts)
            eligible = [d for d in devices if self.devices.eligibility(d).eligible]
            if devices and not eligible:
                raise DevicesInUse.everywhere()
            held_ids = {r.worker.device.id for r in residents()
                        if r.worker.running and r.worker.device is not None}
            if len(held_ids) >= self.max_gpus:
                raise EngineBusy(f"this server already holds {len(held_ids)} of the "
                                 f"{self.max_gpus} GPU(s) it may use")
            free = [d for d in eligible
                    if d.id not in held_ids and d.is_free and d.has_room(need_mib)]
            if not free:
                raise EngineBusy(f"no free GPU has {need_mib} MiB for another replica")
        except BaseException:
            self._turn.release()
            raise
        self._metrics.placed(self._probe_name, "scale_out", time.perf_counter() - began)
        return Seat(max(free, key=lambda d: d.index), 0.0, self._turn.release, self.agent)

    async def _find(self, need: int, residents: Callable[[], Sequence[Resident]],
                    offloadable: bool, accepts: Optional[Callable[["Device"], bool]] = None
                    ) -> tuple["Device", float, str]:
        """The device, the share offloaded, and the step that found it (``best_fit``,
        ``new_gpu`` or ``offload``; ``after_unload`` once idle models were unloaded for it,
        ``after_drain`` once busy ones were drained)."""
        draining: list[Resident] = []
        #: Where room was made: the device the load takes, should it be held no more.
        emptied: set[str] = set()
        told = False

        def step(own: str) -> str:
            return "after_drain" if draining else "after_unload" if emptied else own

        try:
            while True:
                changed = self._changed
                devices = self._devices(accepts)
                running = [r for r in residents()
                           if r.worker.running and r.worker.device is not None]
                eligible = [d for d in devices if self.devices.eligibility(d).eligible]
                if devices and not eligible:
                    raise DevicesInUse.everywhere()
                held_ids = list(dict.fromkeys(r.worker.device.id for r in running))
                held = [d for d in eligible if d.id in held_ids]
                room = {d.id: self._room(d, running) for d in eligible}
                fits = [d for d in held if room[d.id] >= need]
                if fits:
                    return min(fits, key=lambda d: room[d.id]), 0.0, step("best_fit")
                fresh = [d for d in eligible if d.id not in held_ids]
                if len(held_ids) < self.max_gpus:
                    free = [d for d in fresh if d.is_free and d.has_room(need)]
                    if free:
                        return (max(free, key=lambda d: (d.id in emptied, d.index)), 0.0,
                                step("new_gpu"))
                elif not held:
                    if accepts is not None and self._held_elsewhere(held_ids):
                        # Every GPU it may hold runs models this one cannot share: give up an
                        # idle one, so a GPU it can take is free to hold (nothing busy goes).
                        idle_elsewhere = self._idle_gpu(running, held_ids)
                        takes = [d for d in eligible if d.id not in held_ids and d.is_free
                                 and (d.has_room(need) or offloadable)]
                        if idle_elsewhere and takes:
                            await self._give_up(idle_elsewhere)
                            continue
                        raise EngineBusy(f"the {self.max_gpus} GPU(s) this server may hold are "
                                         "held, and none of them can run this model")
                    raise DevicesInUse.held(held_ids)
                idle = self._evictions(need, held, running, room, idle_only=True)
                if idle:
                    for resident in idle:
                        emptied.add(resident.worker.device.id)
                        await resident.worker.unload("making room for another model")
                    continue
                if offloadable:
                    seats = held + ([d for d in fresh if d.is_free]
                                    if len(held_ids) < self.max_gpus else [])
                    offload = self._offload(need, seats, room)
                    if offload is not None:
                        return (*offload, step("offload"))
                victims = self._evictions(need, held, running, room, idle_only=False)
                if victims is None:
                    raise EngineBusy(f"no GPU this server may use has {need} MiB for it, even "
                                     "with every model of its own there unloaded")
                for resident in victims:
                    if resident not in draining:
                        resident.pool.drain()
                        draining.append(resident)
                if not told:
                    told = True
                    names = ", ".join(repr(r.name) for r in victims)
                    _LOG.info("waiting for %s to finish, to take its place on %s", names,
                              victims[0].worker.device.id)
                await changed.wait()
        finally:
            for resident in draining:
                resident.pool.undrain()

    @staticmethod
    async def _give_up(residents: Sequence[Resident]) -> None:
        """Unload ``residents`` (one GPU's, all idle): every door closed before the first
        unload, so none admits a request while another is going; a resident that became busy
        meanwhile stays. The doors open again after, however this ends."""
        for resident in residents:
            resident.pool.drain()
        try:
            for resident in residents:
                if resident.idle:
                    await resident.worker.unload("making room for another model")
        finally:
            for resident in residents:
                resident.pool.undrain()

    @staticmethod
    def _idle_gpu(running: Sequence[Resident], held_ids: Sequence[str]) -> list[Resident]:
        """The residents of the held GPU idle the longest, every one of them idle; none when
        each held GPU has a busy one."""
        best: list[Resident] = []
        best_idle = -1.0
        for device_id in held_ids:
            here = [r for r in running if r.worker.device.id == device_id]
            if here and all(r.idle for r in here):
                idle_for = min(r.worker.idle_seconds() for r in here)
                if idle_for > best_idle:
                    best, best_idle = here, idle_for
        return best

    def _held_elsewhere(self, held_ids: Sequence[str]) -> bool:
        """Whether a held GPU is still one a new model may start on, only not this one's."""
        return any(d.id in held_ids and self.devices.eligibility(d).eligible
                   for d in self.devices.effective_devices())

    @staticmethod
    def _room(device: "Device", running: Sequence[Resident]) -> int:
        """What a new replica may take on ``device``: what is free there, and what its residents
        have not declared, whichever is less; anything where the memory is not known."""
        if not device.memory_known:
            return sys.maxsize
        declared = sum(r.required_mib for r in running if r.worker.device.id == device.id)
        return min(device.free_mib, device.memory_total_mib - declared)

    @staticmethod
    def _evictions(need: int, held: Sequence["Device"], running: Sequence[Resident],
                   room: dict, *, idle_only: bool) -> Optional[list[Resident]]:
        """The fewest least-recently-used residents of one held device whose going leaves
        ``need`` there (only idle ones with ``idle_only``); None when no device has such."""
        best: Optional[list[Resident]] = None
        for device in held:
            here = sorted((r for r in running if r.worker.device.id == device.id),
                          key=lambda r: -r.worker.idle_seconds())
            chosen, freed = [], 0
            for resident in here:
                if idle_only and not resident.idle:
                    continue
                chosen.append(resident)
                freed += resident.required_mib
                if room[device.id] + freed >= need:
                    if best is None or len(chosen) < len(best):
                        best = chosen
                    break
        return best

    def _offload(self, need: int, seats: Sequence["Device"],
                 room: dict) -> Optional[tuple["Device", float]]:
        """The seat keeping the least of the weights in system RAM, within ``max_offload`` of
        them and the RAM free; None when there is none."""
        best: Optional[tuple["Device", float]] = None
        for device in seats:
            here = room.get(device.id, 0)
            if here <= 0 or here >= need:
                continue
            share = math.ceil((need - here) / need * 100) / 100
            if share > self.max_offload:
                continue
            ram = self._host_ram_free(device)
            if ram is not None and ram < need - here:
                continue
            if best is None or share < best[1]:
                best = (device, share)
        return best
