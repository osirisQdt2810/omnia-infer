"""One device, and the definition of "free" on a machine other people share.

A device counts as free only when every busy signal agrees (see :attr:`Device.is_free`); the
probe that lists devices and picks one lives in :mod:`~omnia_infer.devices.probe`.
"""

from __future__ import annotations

import dataclasses

#: A device holding less than this many MiB counts as idle. Not zero: the driver itself, and a
#: display server on GPU 0, hold a few tens of MiB on a device nobody is computing on.
IDLE_MEMORY_MIB = 512
#: Utilisation at or above this means somebody is computing, whatever the memory says.
IDLE_UTILIZATION_PCT = 10


class DeviceError(RuntimeError):
    """The devices could not be read. Never guess one in that case."""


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

    @property
    def id(self) -> str:
        return f"{self.backend}:{self.index}"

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

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "memory_total_mib": self.memory_total_mib,
            "memory_used_mib": self.memory_used_mib,
            "utilization_pct": self.utilization_pct,
            "free": self.is_free,
        }
