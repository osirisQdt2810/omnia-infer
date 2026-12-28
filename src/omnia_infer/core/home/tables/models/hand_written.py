"""The hand-written ``[[models]]`` table of a home's ``config.toml``: one model the gateway
serves as written, never resolved through the catalog (§2.9).

    KINDS             what a model may be for
    CpuBusyOverride   ``[models.when_cpu_busy]``: what changes when the CPU is busy
    ModelSpec         one ``[[models]]`` entry
    SectionReader     reads and checks one entry

Unknown keys are errors — a typo that silently falls back to a default is a model that quietly
never runs.
"""

from __future__ import annotations

import dataclasses
import re
from typing import Any, Optional

from omnia_infer.client.schemas.values import Kind
from omnia_infer.core.errors import ConfigError

#: What a model may be for.
KINDS = tuple(kind.value for kind in Kind)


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
    #: own ReplicaPool always picks its own free loopback port); kept only so an old config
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


#: A model's id names its log file, so it is held to what is safe in one.
_MODEL_ID = r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}"


class SectionReader:
    """Turns a parsed ``[[models]]`` entry into a checked :class:`ModelSpec`."""

    def model(self, raw: dict[str, Any], index: int) -> ModelSpec:
        where = f"[[models]] #{index + 1}"
        for key in ("id", "kind", "engine"):
            if key not in raw:
                raise ConfigError(f"{where}: missing {key!r}")
        model_id = raw["id"]
        if not isinstance(model_id, str) or not re.fullmatch(_MODEL_ID, model_id):
            # Accepted, "Qwen/Qwen2.5-1.5B" loads, and then every start fails to open its log.
            raise ConfigError(f"{where}: id {model_id!r} must be 1 to 64 letters, digits, '.', "
                              "'_' or '-', starting with a letter or digit: it names the model's "
                              "log file")
        if raw["kind"] not in KINDS:
            raise ConfigError(f"{where}: kind must be one of {KINDS}, not {raw['kind']!r}")
        # 0.6 never reads this back (ReplicaPool always picks its own free port): checked only
        # when an old config still names one, so a real typo there is still caught.
        if "port" in raw:
            self._check_whole(raw["port"], where, "port", 1, 65535)
        # Compared with each device's free memory at every start: a string there fails them all.
        self._check_whole(raw.get("required_mib", 0), where, "required_mib", 0)
        if "when_cpu_busy" in raw:
            raw = {**raw, "when_cpu_busy": self._cpu_busy_override(raw["when_cpu_busy"], where)}
        if not isinstance(raw.get("probe", ""), str):
            raise ConfigError(f"{where}: probe must be a device probe's name, not "
                              f"{raw['probe']!r}")
        spec = self._build(ModelSpec, raw, where)
        return dataclasses.replace(spec, options=dict(spec.options))

    def _cpu_busy_override(self, raw: Any, where: str) -> CpuBusyOverride:
        """A ``[models.when_cpu_busy]`` table. Its options are checked by the model's engine, as
        the model's own are."""
        where = f"{where} when_cpu_busy"
        if not isinstance(raw, dict):
            raise ConfigError(f"{where}: must be a table, not {raw!r}")
        override = self._build(CpuBusyOverride, raw, where)
        if override.required_mib is not None:
            self._check_whole(override.required_mib, where, "required_mib", 0)
        if not isinstance(override.options, dict):
            raise ConfigError(f"{where}: options must be a table, not {override.options!r}")
        return dataclasses.replace(override, options=dict(override.options))

    @staticmethod
    def _build(cls: type, raw: dict[str, Any], where: str):
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ConfigError(f"[{where}]: unknown key(s): {', '.join(sorted(unknown))}")
        return cls(**raw)

    @staticmethod
    def _check_whole(value: Any, where: str, name: str, low: int,
                     high: Optional[int] = None) -> None:
        # A bool is an int to Python, and `port = true` is not a port.
        if (isinstance(value, bool) or not isinstance(value, int) or value < low
                or (high is not None and value > high)):
            span = f"from {low} to {high}" if high is not None else f"of {low} or more"
            raise ConfigError(f"{where}: {name} must be a whole number {span}, not {value!r}")
