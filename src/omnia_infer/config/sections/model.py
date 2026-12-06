"""``[[models]]``: one model the gateway serves, and what changes when the CPU is busy."""

from __future__ import annotations

import dataclasses
from typing import Any, Optional

#: What a model may be for.
KINDS = ("text", "image", "stt")


@dataclasses.dataclass(frozen=True)
class CpuBusyOverride:
    """A model's ``[models.when_cpu_busy]`` table: what changes when it starts on a busy CPU.

    Laid over the model shallowly: ``required_mib`` replaces the model's own, and each option
    named here replaces that option whole (a list is not merged item by item).
    """

    required_mib: Optional[int] = None
    options: dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class ModelSpec:
    """One model the gateway serves: what clients call it, what it is for, and how it runs."""

    id: str
    kind: str
    engine: str
    #: 0.5's own fixed listen port — no longer read by anything that starts a worker (0.6's
    #: own WorkerPool always picks its own free loopback port); kept only so an old config
    #: naming one is not a config error, and defaults to 0 (unset) for one that never did.
    port: int = 0
    #: Device memory the model needs, so a device without the room is never chosen.
    required_mib: int = 0
    #: Engine-specific settings, validated by the engine's own ``Options`` type.
    options: dict[str, Any] = dataclasses.field(default_factory=dict)
    #: What changes when the host's CPU is busy at the moment the model starts.
    when_cpu_busy: Optional[CpuBusyOverride] = None
    #: The device probe that places this model; "" for ``[devices] probe``. A managed home
    #: puts a model chosen in CPU mode on ``cpu`` while its others run on the GPU.
    probe: str = ""

    def profile(self, cpu_busy: bool) -> "ModelSpec":
        """This model as it starts with the CPU busy or not: itself, or with ``when_cpu_busy``
        laid over it (which then has no override of its own left)."""
        override = self.when_cpu_busy
        if not cpu_busy or override is None:
            return self
        required = self.required_mib if override.required_mib is None else override.required_mib
        return dataclasses.replace(self, required_mib=required,
                                   options={**self.options, **override.options},
                                   when_cpu_busy=None)
