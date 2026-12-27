"""Whether a probe's hardware can run a managed llama.cpp build here, and if not, why.

Every probe answers :meth:`~omnia_infer.core.devices.probe.DeviceProbe.support` for a
:class:`~omnia_infer.core.devices.machine.host.Host`. A refusal carries a stable ``reason_code`` a
client can translate, and an English ``reason`` it can show when it does not know the code.

Holds: ``Reason``, ``Support``.
"""

from __future__ import annotations

import dataclasses


class Reason:
    """The reason codes: stable, so a client may translate them."""

    NO_GPU = "no_gpu"
    DRIVER_MISSING = "driver_missing"
    DRIVER_TOO_OLD = "driver_too_old"
    UNSUPPORTED_OS = "unsupported_os"
    UNSUPPORTED_HARDWARE = "unsupported_hardware"
    VULKAN_MISSING = "vulkan_missing"
    #: Nothing is pinned for this OS, architecture and backend.
    NO_BUILD = "no_build"
    #: A build is pinned, but this Linux's glibc or libstdc++ is older than it needs.
    GLIBC_TOO_OLD = "glibc_too_old"
    #: The llama-server set for this home (``[managed] llamacpp_binary``) cannot run.
    ENGINE_UNUSABLE = "engine_unusable"
    #: The refusals that are about the llama.cpp server, not the hardware: a mode refused for one
    #: of them runs once a usable llama-server is given.
    ENGINE = (NO_BUILD, GLIBC_TOO_OLD, ENGINE_UNUSABLE)


@dataclasses.dataclass(frozen=True)
class Support:
    """One probe's answer: its hardware is here (``found``) and usable (``supported``), or not."""

    #: The hardware this probe looks for is on this machine, usable or not.
    found: bool
    supported: bool
    #: The llama.cpp build it runs on: ``cpu``, ``metal``, ``cuda`` or ``vulkan``.
    backend: str = ""
    reason_code: str = ""
    reason: str = ""

    @classmethod
    def ready(cls, backend: str) -> Support:
        return cls(found=True, supported=True, backend=backend)

    @classmethod
    def refused(cls, code: str, reason: str, *, found: bool = True) -> Support:
        return cls(found=found, supported=False, reason_code=code, reason=reason)

    @classmethod
    def absent(cls) -> Support:
        """Nothing of this probe's on this machine."""
        return cls.refused(Reason.NO_GPU, "No GPU was found; CPU mode only.", found=False)

    def to_dict(self) -> dict:
        return {"supported": self.supported, "backend": self.backend,
                "reason_code": self.reason_code, "reason": self.reason}
