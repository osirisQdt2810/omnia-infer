"""Where a model can run: a :class:`DeviceProbe` lists the devices of one kind of hardware.

It knows how to pin a process to one of them. Everything else — "is it free", "which one do we
take", "share the card we already hold" — is decided HERE and in :class:`Device`, once, so
NVIDIA, ROCm, Apple Silicon and CPU cannot disagree.
"""

from __future__ import annotations

import abc
import dataclasses
from typing import ClassVar, Iterable, Optional

from omnia_infer.devices.device import Device
from omnia_infer.devices.machine import Host
from omnia_infer.devices.support import Support


class DeviceProbe(abc.ABC):
    """Lists the devices of one kind of hardware. Subclass + ``@register_device_probe``."""

    #: Lower runs first when the config says ``probe = "auto"``.
    priority: ClassVar[int] = 100
    registry_name: ClassVar[str] = ""
    #: Every device is this user's own (``[devices] exclusive``): see :meth:`pick`.
    exclusive: bool = False

    @classmethod
    @abc.abstractmethod
    def available(cls) -> bool:
        """Whether this hardware is present here (cheap: a binary on PATH, a platform check)."""

    @classmethod
    def support(cls, host: Host) -> Support:
        """Whether a managed llama.cpp build can run on this hardware on ``host``, and on which
        backend; a refusal says why. Cheap, like :meth:`available`: it never loads a model."""
        return Support.absent()

    @abc.abstractmethod
    def list_devices(self) -> list[Device]:
        """Every device, in index order.

        Raises:
            DeviceError: when they cannot be read at all.
        """

    def effective_devices(self) -> list[Device]:
        """:meth:`list_devices`, each device this user's own when :attr:`exclusive` says so: a
        desktop's GPU is never idle by a shared server's measure, as the display holds its
        memory."""
        found = self.list_devices()
        if self.exclusive:
            found = [dataclasses.replace(d, exclusive=True) for d in found]
        return found

    def pick(self, required_mib: int, prefer: Iterable[str] = (), *,
             single_device: bool = False, computes: bool = True) -> Optional[Device]:
        """A device with ``required_mib`` to spare, preferring one we ALREADY hold.

        Two models are meant to share one device: a device we hold is not "free" by any honest
        definition, and asking for a free one would take a SECOND from the pool. So fill the one
        we are on until it cannot take the load, then fall back to an idle one — the highest
        index, leaving low indices (often the display GPU) for people. With ``single_device``
        there is no falling back: a device we hold, or none. ``computes`` False is a model that
        runs on the CPU and only takes a place: any device, free or not.
        """
        prefer = tuple(prefer)
        devices = {d.id: d for d in self.effective_devices()}
        if not computes:
            # A model that runs on the CPU beside these devices only holds a place on one: any
            # will do, someone else's busy one included, and the one we hold first.
            held = [devices[i] for i in prefer if i in devices]
            return (held or sorted(devices.values(), key=lambda d: -d.index) or [None])[0]
        for wanted in prefer:
            held = devices.get(wanted)
            if held is not None and held.has_room(required_mib):
                return held
        if single_device and prefer:
            return None
        free = [d for d in devices.values() if d.is_free and d.has_room(required_mib)]
        return max(free, key=lambda d: d.index) if free else None
