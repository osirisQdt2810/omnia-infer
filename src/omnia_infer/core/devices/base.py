"""Devices: one device, the probe that lists one kind of hardware's devices and picks one, and
the registry of probes.

    Device, DeviceError     one device, and the definition of "free" on a shared machine
    Eligibility, EligibilityCode, DevicesInUse
                            whether ``[devices] exclusive`` lets a model start on a device (and
                            why, as a code), and the refusal when it lets none
    DeviceProbe             lists one kind of hardware's devices, and picks one
    DEVICE_PROBES, register_device_probe, detect()
                            the probe registry, and ``detect()`` for ``probe = "auto"``

A probe knows how to pin a process to one of its devices. Everything else — "is it free", "which
one do we take", "share the card we already hold" — is decided HERE, once, so NVIDIA, ROCm,
Apple Silicon and CPU cannot disagree. A device counts as free only when every busy signal
agrees (see :attr:`Device.is_free`).
"""

from __future__ import annotations

import abc
import dataclasses
import enum
from types import MappingProxyType
from typing import ClassVar, Iterable, Mapping, Optional

from omnia_infer.core.devices.compatibility.support import Support
from omnia_infer.core.devices.machine.host import Host
from omnia_infer.core.registry import Registry

#: A device holding less than this many MiB counts as idle. Not zero: the driver itself, and a
#: display server on GPU 0, hold a few tens of MiB on a device nobody is computing on.
IDLE_MEMORY_MIB = 512
#: Utilisation at or above this means somebody is computing, whatever the memory says.
IDLE_UTILIZATION_PCT = 10


class DeviceError(RuntimeError):
    """The devices could not be read. Never guess one in that case."""


class DevicesInUse(RuntimeError):
    """Every GPU holds another user's process (``[devices] exclusive``): nothing is started on
    a shared card, and nothing of anyone else's is touched."""

    reason_code = "in_use_by_another_user"

    @classmethod
    def everywhere(cls) -> DevicesInUse:
        return cls("every GPU is in use by another user; nothing is started on a shared GPU")

    @classmethod
    def held(cls, device_ids: Iterable[str]) -> DevicesInUse:
        """Every GPU this server holds has become another user's too, and ``[devices]
        max_gpus`` lets it take no other."""
        return cls(f"{', '.join(device_ids)} is now in use by another user, and "
                   "[devices] max_gpus allows no other GPU")


class EligibilityCode(str, enum.Enum):
    """Why a device is eligible or not, as a program reads it (the agent protocol carries it,
    D10); :attr:`Eligibility.reason` says the same to a person."""

    UNSPECIFIED = "unspecified"
    OFF = "off"
    UNSEEN = "unseen"
    IDLE = "idle"
    OURS = "ours"
    FOREIGN = "foreign"


@dataclasses.dataclass(frozen=True)
class Eligibility:
    """Whether a new model may start on a device under ``[devices] exclusive``, and why. The
    reasons name no other user: "in use by another user" is all ``/admin/machine`` says."""

    eligible: bool
    reason: str
    #: The reason as a code. Not compared: two eligibilities that say the same are equal.
    code: EligibilityCode = dataclasses.field(default=EligibilityCode.UNSPECIFIED,
                                              compare=False)

    OFF: ClassVar[str] = "exclusive placement is off ([devices] exclusive = false)"
    UNSEEN: ClassVar[str] = "this backend does not show who uses the device"
    IDLE: ClassVar[str] = "no processes"
    OURS: ClassVar[str] = "only this server's own processes"
    FOREIGN: ClassVar[str] = "in use by another user"


@dataclasses.dataclass(frozen=True)
class Device:
    """One device, as its probe reports it."""

    backend: str
    index: int
    name: str
    memory_total_mib: int
    memory_used_mib: int = 0
    utilization_pct: int = 0
    #: True when some process holds a compute context here, whatever its memory says.
    has_compute_apps: bool = False
    #: Environment that pins a process to exactly this device (e.g. CUDA_VISIBLE_DEVICES).
    env: tuple[tuple[str, str], ...] = ()
    #: A device only this user runs on (a laptop). Busy signals do not apply there.
    exclusive: bool = False
    #: Whether the probe read who owns this device's compute processes (NVIDIA, ROCm); the two
    #: counts below mean nothing where it did not.
    owners_known: bool = False
    #: Compute processes here this server's own OS user runs.
    own_apps: int = 0
    #: Compute processes here anyone else runs, or whose owner could not be read.
    foreign_apps: int = 0
    #: The node the device is on, set by a coordinator of several machines only: a probe and
    #: an agent leave it empty, and an id without it is this machine's own.
    node: str = ""

    @property
    def id(self) -> str:
        """``nvidia:0``; ``gpu-b/nvidia:0`` on node ``gpu-b``."""
        own = f"{self.backend}:{self.index}"
        return f"{self.node}/{own}" if self.node else own

    @property
    def free_mib(self) -> int:
        """Memory not allocated here — what a SECOND load has to fit into."""
        return max(0, self.memory_total_mib - self.memory_used_mib)

    @property
    def memory_known(self) -> bool:
        """Whether the probe could read this device's memory. A Vulkan GPU's it cannot: reported
        as 0, it is unknown, not empty, and a model is not refused for it."""
        return self.memory_total_mib > 0

    def has_room(self, required_mib: int) -> bool:
        """Whether ``required_mib`` fits in what is free here; anything does where the memory is
        not known."""
        return not self.memory_known or self.free_mib >= required_mib

    @property
    def is_free(self) -> bool:
        """Whether we may take this device.

        On a shared GPU, three signals must all agree, because each misses a case the others
        catch: a just-started process holds a context before it allocates; a process between
        batches shows 0% utilisation while holding gigabytes; a leaked context holds memory
        with no live process. A wrong answer fails towards NOT starting.
        """
        if self.exclusive:
            return True
        return (
            not self.has_compute_apps
            and self.memory_used_mib < IDLE_MEMORY_MIB
            and self.utilization_pct < IDLE_UTILIZATION_PCT
        )

    def eligibility(self, user_exclusive: bool) -> Eligibility:
        """Whether a new model may start here: with ``user_exclusive``, only where no compute
        process is another user's. A backend that cannot see its processes keeps 0.7.1's
        behaviour."""
        if not user_exclusive:
            return Eligibility(True, Eligibility.OFF, EligibilityCode.OFF)
        if not self.owners_known:
            return Eligibility(True, Eligibility.UNSEEN, EligibilityCode.UNSEEN)
        if self.foreign_apps:
            return Eligibility(False, Eligibility.FOREIGN, EligibilityCode.FOREIGN)
        if self.own_apps:
            return Eligibility(True, Eligibility.OURS, EligibilityCode.OURS)
        return Eligibility(True, Eligibility.IDLE, EligibilityCode.IDLE)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "memory_total_mib": self.memory_total_mib,
            "memory_used_mib": self.memory_used_mib,
            "utilization_pct": self.utilization_pct,
            "free": self.is_free,
        }


class DeviceProbe(abc.ABC):
    """Lists the devices of one kind of hardware. Subclass + ``@register_device_probe``."""

    #: Lower runs first when the config says ``probe = "auto"``.
    priority: ClassVar[int] = 100
    registry_name: ClassVar[str] = ""
    #: Every device is this user's own, its busy signals waived (the Container's
    #: ``shared_gpus`` off): see :meth:`pick`.
    exclusive: bool = False
    #: ``[devices] exclusive``: a model computing on a device starts only where every compute
    #: process is this server's own OS user's (:meth:`Device.eligibility`). On unless the
    #: operator turns it off.
    user_exclusive: bool = True
    #: The device indices this server may use (``serve --gpus``); None: every one.
    indices: Optional[frozenset[int]] = None
    #: The last read's compute processes this machine lists no process for (another PID
    #: namespace), by device id; counted as another's on their device. They stay on this
    #: machine: a node reports what :class:`~omnia_infer.core.devices.ownership.HiddenApps` made of
    #: them.
    hidden_apps: Mapping[str, frozenset[int]] = MappingProxyType({})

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
        memory. Only the :attr:`indices` this server may use, when they are set."""
        found = self.list_devices()
        if self.indices is not None:
            found = [d for d in found if d.index in self.indices]
        if self.exclusive:
            found = [dataclasses.replace(d, exclusive=True) for d in found]
        return found

    def eligibility(self, device: Device) -> Eligibility:
        """:meth:`Device.eligibility` under this probe's :attr:`user_exclusive`."""
        return device.eligibility(self.user_exclusive)

    def pick(self, required_mib: int, prefer: Iterable[str] = (), *,
             computes: bool = True) -> Optional[Device]:
        """A device with ``required_mib`` to spare, preferring one we ALREADY hold.

        Two models are meant to share one device: a device we hold is not "free" by any honest
        definition, and asking for a free one would take a SECOND from the pool. So fill the one
        we are on until it cannot take the load, then fall back to an idle one — the highest
        index, leaving low indices (often the display GPU) for people. ``computes`` False is a
        model that runs on the CPU and only takes a place: any device, free or not. (The
        gateway's own placement — how many GPUs it holds, making room — is the serving layer's
        ``Placement``.)

        A model that computes considers only the devices :meth:`Device.eligibility` allows,
        read again at every call: a card we hold that another user has since started on is not
        loaded again (what already runs there is left alone; that is not decided here).

        Raises:
            DevicesInUse: there are devices, and every one is another user's.
        """
        prefer = tuple(prefer)
        devices = {d.id: d for d in self.effective_devices()}
        if not computes:
            # A model that runs on the CPU beside these devices only holds a place on one: any
            # will do, someone else's busy one included, and the one we hold first.
            held = [devices[i] for i in prefer if i in devices]
            return (held or sorted(devices.values(), key=lambda d: -d.index) or [None])[0]
        shared = {i for i, d in devices.items() if not self.eligibility(d).eligible}
        if devices and len(shared) == len(devices):
            raise DevicesInUse.everywhere()
        devices = {i: d for i, d in devices.items() if i not in shared}
        for wanted in prefer:
            held = devices.get(wanted)
            if held is not None and held.has_room(required_mib):
                return held
        free = [d for d in devices.values() if d.is_free and d.has_room(required_mib)]
        return max(free, key=lambda d: d.index) if free else None


DEVICE_PROBES: Registry[DeviceProbe] = Registry("device probe")
register_device_probe = DEVICE_PROBES.register


def device_probes() -> Registry[DeviceProbe]:
    """Every probe there is, by name: one folder each under ``probes/``."""
    return DEVICE_PROBES.fill("omnia_infer.core.devices.probes", "probe")


def detect(name: str = "auto") -> DeviceProbe:
    """The probe named ``name``, or for ``auto`` the first available one by priority."""
    # Deliberately inverted: the registry is complete only once the platforms have registered,
    # and this is the one call every path to a probe goes through. Deferred to call time, so it
    # is not an import cycle.
    device_probes()
    if name != "auto":
        cls = DEVICE_PROBES.get(name)
        if not cls.available():
            raise DeviceError(f"device probe {name!r} is configured but not available here")
        return cls()
    for _name, cls in sorted(DEVICE_PROBES.items(), key=lambda item: item[1].priority):
        if cls.available():
            return cls()
    raise DeviceError("no device probe is available on this machine")
