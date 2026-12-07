"""``Placement``: which device a new replica starts on, and turn-taking on a shared one.

0.5's rules, carried over: prefer a device already held (models share one); with
``[devices] single_device``, only that device will do — stopping the idle resident in the way
when there is one, refusing when every resident is still busy past ``drain_timeout_seconds``.
With ``[devices] exclusive`` (the probe's ``user_exclusive``), a device another user computes
on is never chosen, held or not: the probe's ``DevicesInUse`` reaches the caller as it is.

Holds: ``EngineBusy``, ``Resident``, ``Placement``.
"""

from __future__ import annotations

import asyncio
import dataclasses
import sys
import time
from typing import TYPE_CHECKING, Callable, ClassVar, Sequence

from omnia_infer.devices import DevicesInUse

if TYPE_CHECKING:
    from omnia_infer.devices import Device, DeviceProbe
    from omnia_infer.inference.serving.replicas.worker import Worker


class EngineBusy(RuntimeError):
    """No device has room right now. A thing to wait out (503), not a bug to report."""


@dataclasses.dataclass(frozen=True)
class Resident:
    """One running replica sharing a probe with the one being placed."""

    model_id: str
    worker: "Worker"
    required_mib: int
    in_flight: Callable[[], int]


class Placement:
    drain_timeout_seconds: ClassVar[float] = 300.0
    drain_poll_seconds: ClassVar[float] = 0.1

    def __init__(self, probe: "DeviceProbe", *, single_device: bool = False) -> None:
        self.probe = probe
        self.single_device = single_device
        self._lock = asyncio.Lock()

    def held_device_ids(self, residents: Sequence[Resident]) -> list[str]:
        return [r.worker.device.id for r in residents if r.worker.running
               and r.worker.device is not None]

    async def place(self, need_mib: int, residents: Sequence[Resident], *,
                   computes: bool = True, make_room: bool = True) -> "Device":
        """A device with ``need_mib`` to spare for a new replica.

        Raises:
            EngineBusy: no device has the room (or, on ``single_device``, the residents in the
                way stayed busy past the drain timeout).
            DevicesInUse: every device is another user's (or, on ``single_device``, the one we
                hold is).
        """
        if not self.single_device:
            device = self.probe.pick(need_mib, self.held_device_ids(residents), computes=computes)
            if device is None:
                raise EngineBusy(f"no device has {need_mib} MiB free right now")
            return device
        async with self._lock:
            return await self._place_single_device(need_mib, residents, computes, make_room)

    async def _place_single_device(self, need_mib: int, residents: Sequence[Resident],
                                   computes: bool, make_room: bool) -> "Device":
        deadline = time.monotonic() + self.drain_timeout_seconds
        told = False
        while True:
            held = [r for r in residents if r.worker.running and r.worker.device is not None]
            if not held:
                device = self.probe.pick(need_mib, (), single_device=True, computes=computes)
                if device is None:
                    raise EngineBusy(f"no device has {need_mib} MiB free right now")
                return device
            device_id = held[0].worker.device.id
            same = [r for r in held if r.worker.device.id == device_id]
            if computes and not self._ours(device_id):
                raise DevicesInUse.held([device_id])
            if self._room(device_id, same) >= need_mib:
                device = next((d for d in self.probe.list_devices() if d.id == device_id), None)
                if device is not None:
                    return device
            names = ", ".join(repr(r.model_id) for r in same)
            if not make_room:
                raise EngineBusy(f"it does not fit beside {names} on {device_id}; it starts "
                                 "when it is asked for")
            idle = None
            while all(r.worker.running for r in same):
                idle = next((r for r in same if r.in_flight() == 0), None)
                if idle is not None:
                    break
                if time.monotonic() >= deadline:
                    raise EngineBusy(f"{names} still had requests in flight after "
                                     f"{self.drain_timeout_seconds:.0f}s; nothing was started")
                if not told:
                    told = True
                    print(f"waiting for {names} to finish on {device_id}, to take its place",
                         flush=True)
                await asyncio.sleep(self.drain_poll_seconds)
            if idle is not None:
                await idle.worker.unload("making room for another model")

    def _ours(self, device_id: str) -> bool:
        """Whether a new model may still start on ``device_id`` (``[devices] exclusive``)."""
        device = next((d for d in self.probe.list_devices() if d.id == device_id), None)
        return device is None or self.probe.eligibility(device).eligible

    def _room(self, device_id: str, same: Sequence[Resident]) -> int:
        device = next((d for d in self.probe.list_devices() if d.id == device_id), None)
        if device is None:
            return 0
        if not device.memory_known:
            return sys.maxsize
        declared = sum(r.required_mib for r in same)
        return min(device.free_mib, device.memory_total_mib - declared)
