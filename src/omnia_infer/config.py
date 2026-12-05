"""The gateway's configuration: one TOML file (``configs/*.toml``) read into typed objects.

Relative paths resolve against the deployment's HOME, not the working directory, so a service
started from anywhere finds the same state. The home is ``--home`` or ``OMNIA_INFER_HOME`` where
given (``OMNIA_LLM_HOME``, the 0.3 name, is still read), and otherwise the repository checkout the
package runs from (see :func:`resolve_home`).
Unknown sections, keys, engines or device probes are errors at startup — a typo that silently
falls back to a default is a model that quietly never runs.
"""

from __future__ import annotations

import dataclasses
import os
import re
import sys
from pathlib import Path
from typing import Any, Optional

try:  # stdlib from 3.11; the reference box runs 3.10, where the same parser is `tomli`
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - depends on the interpreter
    import tomli as tomllib  # type: ignore[no-redef]

ROOT = Path(__file__).resolve().parents[2]
#: The environment variable that names the home when ``--home`` does not.
HOME_ENV = "OMNIA_INFER_HOME"
#: What 0.3 (omnia-llm) called it: still read, so a deployed unit file keeps its home.
LEGACY_HOME_ENV = "OMNIA_LLM_HOME"
#: The home of an installed package run without one: its own folder is inside site-packages.
INSTALLED_HOME = Path("~/.omnia-infer")
#: Where 0.3 kept that home: used while it exists and the new one does not.
LEGACY_INSTALLED_HOME = Path("~/.omnia-llm")
KINDS = ("text", "image", "stt")
#: The modes a managed home runs in.
MODES = ("cpu", "gpu")
#: A model's id names its log file, so it is held to what is safe in one.
_MODEL_ID = r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}"


class ConfigError(ValueError):
    """The configuration cannot be run as written."""


def resolve_home(explicit: str | Path | None = None) -> Path:
    """The folder a deployment's relative paths, state and downloads live under.

    ``explicit`` (``--home``) first, then ``OMNIA_INFER_HOME`` (or 0.3's ``OMNIA_LLM_HOME``).
    Otherwise the checkout this package runs from, as a hand-run checkout always did; an installed
    package, whose own folder is inside site-packages, falls back to ``~/.omnia-infer`` instead of
    writing there, or to 0.3's ``~/.omnia-llm`` while only that one exists.
    """
    chosen = explicit or os.environ.get(HOME_ENV) or os.environ.get(LEGACY_HOME_ENV)
    if chosen:
        return Path(chosen).expanduser().resolve()
    if (ROOT / "pyproject.toml").is_file():
        return ROOT
    home, legacy = INSTALLED_HOME.expanduser(), LEGACY_INSTALLED_HOME.expanduser()
    if not home.exists() and legacy.is_dir():
        print(f"omnia-infer: using the 0.3 home {legacy}; rename it to {home} to drop this "
              "notice", file=sys.stderr)
        return legacy
    return home


@dataclasses.dataclass(frozen=True)
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8721
    #: Minutes with no request before a model is stopped and its device handed back. The
    #: default only: a client may override it at runtime (``PUT /settings``).
    idle_timeout_minutes: float = 30.0
    reaper_interval_seconds: float = 20.0
    #: The 1-minute load average per CPU at or above which the host's CPU counts as busy when a
    #: model starts: the model then starts with its ``when_cpu_busy`` settings.
    cpu_busy_load: float = 0.7

    @property
    def idle_timeout_seconds(self) -> float:
        return self.idle_timeout_minutes * 60.0


@dataclasses.dataclass(frozen=True)
class PathsConfig:
    #: What this deployment owns at runtime: tokens, the legacy key, logs.
    state: Path = ROOT / "state"
    #: Downloaded model weights. Inside the repository, so everything the server fetched sits
    #: in one folder that can be measured, moved or deleted, rather than in a home-wide cache.
    model_cache: Path = ROOT / ".model-cache"

    @classmethod
    def under(cls, home: Path) -> "PathsConfig":
        """The default layout inside ``home``: ``state/`` and ``.model-cache/``."""
        return cls(state=home / "state", model_cache=home / ".model-cache")

    @property
    def tokens_file(self) -> Path:
        return self.state / "tokens.json"

    @property
    def settings_file(self) -> Path:
        return self.state / "settings.json"

    @property
    def legacy_key_file(self) -> Path:
        return self.state / "api-key.txt"

    @property
    def logs(self) -> Path:
        return self.state / "logs"

    @property
    def hf_hub_cache(self) -> Path:
        """Hugging Face downloads (vLLM, MLX, diffusers): the hub that HF_HOME set to
        <model_cache>/huggingface used to fill, so nothing downloaded before is fetched again."""
        return self.model_cache / "huggingface" / "hub"

    @property
    def vllm_cache(self) -> Path:
        """vLLM's own cache: its compiled graphs, kept with the weights."""
        return self.model_cache / "vllm"

    @property
    def llama_cache(self) -> Path:
        """llama.cpp's own downloads (``-hf``)."""
        return self.model_cache / "llama.cpp"


@dataclasses.dataclass(frozen=True)
class DevicesConfig:
    #: ``auto`` picks the first available probe by priority (nvidia, rocm, apple, cpu); ``vulkan``
    #: is only ever named, never picked.
    probe: str = "auto"
    #: Every model on ONE device: while any model holds one, the others start there or wait their
    #: turn, never on a second. Off, a model that does not fit beside the others takes a free one.
    single_device: bool = False
    #: Every device is this user's own (a desktop): the busy signals that protect other people
    #: on a shared server do not apply, and a device is free whenever it has the memory.
    exclusive: bool = False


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
    #: Where the engine process listens (loopback only). Each model needs its own.
    port: int
    #: Device memory the model needs, so a device without the room is never chosen.
    required_mib: int = 0
    #: Engine-specific settings, validated by the engine's own ``Options`` type.
    options: dict[str, Any] = dataclasses.field(default_factory=dict)
    #: What changes when the host's CPU is busy at the moment the model starts.
    when_cpu_busy: Optional[CpuBusyOverride] = None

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


@dataclasses.dataclass(frozen=True)
class ManagedConfig:
    """A managed home's ``[managed]`` table: what was chosen for it (``init``, ``PUT /setup``).

    The ``[[models]]`` are rendered from it; it is what a re-``init`` keeps and what the
    capability report calls the selection.
    """

    #: ``cpu`` or ``gpu``.
    mode: str
    #: The pinned text model's id; "" for none.
    text: str = ""
    #: The pinned speech models' ids.
    stt: tuple[str, ...] = ()
    #: A server other people's work shares: devices are not this user's alone, and every model
    #: takes its turn on ONE device.
    shared: bool = False
    #: A llama-server of the operator's own (``init --llamacpp-binary``), run for every
    #: llama.cpp model instead of a prebuilt build; "" for the prebuilt one.
    llamacpp_binary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"mode": self.mode, "text": self.text, "stt": list(self.stt),
                "shared": self.shared, "llamacpp_binary": self.llamacpp_binary}


@dataclasses.dataclass(frozen=True)
class AppConfig:
    server: ServerConfig
    paths: PathsConfig
    devices: DevicesConfig
    models: tuple[ModelSpec, ...]
    source: Optional[Path] = None
    #: The folder relative paths resolved against (see :func:`resolve_home`).
    home: Path = ROOT
    #: A managed home's selection; None for a config written by hand.
    managed: Optional[ManagedConfig] = None

    @classmethod
    def load(cls, path: Path, *, home: Path = ROOT) -> "AppConfig":
        path = Path(path)
        if not path.is_file():
            raise ConfigError(f"no config file at {path}")
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(data, source=path, home=home)

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, source: Optional[Path] = None,
                  home: Path = ROOT) -> "AppConfig":
        """``data`` as a config; its relative ``[paths]`` resolve against ``home``."""
        unknown = set(data) - {"server", "paths", "devices", "models", "managed"}
        if unknown:
            raise ConfigError(f"unknown section(s): {', '.join(sorted(unknown))}")
        server = _build(ServerConfig, data.get("server", {}), "server")
        _check_whole(server.port, "[server]", "port", 1, 65535)
        for name in ("idle_timeout_minutes", "reaper_interval_seconds", "cpu_busy_load"):
            _check_positive(getattr(server, name), "[server]", name)
        default = PathsConfig.under(home)
        paths_raw = {"state": default.state, "model_cache": default.model_cache,
                     **data.get("paths", {})}
        for key in ("state", "model_cache"):
            value = Path(paths_raw[key]).expanduser()
            paths_raw[key] = value if value.is_absolute() else home / value
        paths = _build(PathsConfig, paths_raw, "paths")
        devices = _build(DevicesConfig, data.get("devices", {}), "devices")
        for name in ("single_device", "exclusive"):
            if not isinstance(getattr(devices, name), bool):
                raise ConfigError(f"[devices]: {name} must be true or false, "
                                  f"not {getattr(devices, name)!r}")
        managed = _managed(data["managed"]) if "managed" in data else None
        models = tuple(_model(raw, i) for i, raw in enumerate(data.get("models", [])))
        if not models and managed is None:
            # A managed home may have no model chosen yet; a config written by hand that serves
            # nothing is a mistake.
            raise ConfigError("no [[models]] configured — there is nothing to serve")
        seen: set[str] = set()
        ports: set[int] = {server.port}
        for model in models:
            if model.id in seen:
                raise ConfigError(f"two models are called {model.id!r}")
            if model.port in ports:
                raise ConfigError(f"model {model.id!r}: port {model.port} is already in use")
            seen.add(model.id)
            ports.add(model.port)
        return cls(server, paths, devices, models, source, home, managed)

    def models_of(self, kind: str) -> list[ModelSpec]:
        return [m for m in self.models if m.kind == kind]


def _build(cls: type, raw: dict[str, Any], where: str):
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = set(raw) - known
    if unknown:
        raise ConfigError(f"[{where}]: unknown key(s): {', '.join(sorted(unknown))}")
    return cls(**raw)


def _check_whole(value: Any, where: str, name: str, low: int, high: Optional[int] = None) -> None:
    # A bool is an int to Python, and `port = true` is not a port.
    if (isinstance(value, bool) or not isinstance(value, int) or value < low
            or (high is not None and value > high)):
        span = f"from {low} to {high}" if high is not None else f"of {low} or more"
        raise ConfigError(f"{where}: {name} must be a whole number {span}, not {value!r}")


def _check_positive(value: Any, where: str, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
        raise ConfigError(f"{where}: {name} must be a number above 0, not {value!r}")


def _model(raw: dict[str, Any], index: int) -> ModelSpec:
    where = f"[[models]] #{index + 1}"
    for key in ("id", "kind", "engine", "port"):
        if key not in raw:
            raise ConfigError(f"{where}: missing {key!r}")
    model_id = raw["id"]
    if not isinstance(model_id, str) or not re.fullmatch(_MODEL_ID, model_id):
        # Accepted, "Qwen/Qwen2.5-1.5B" loads, and then every start fails to open its log.
        raise ConfigError(f"{where}: id {model_id!r} must be 1 to 64 letters, digits, '.', '_' "
                          "or '-', starting with a letter or digit: it names the model's log file")
    if raw["kind"] not in KINDS:
        raise ConfigError(f"{where}: kind must be one of {KINDS}, not {raw['kind']!r}")
    _check_whole(raw["port"], where, "port", 1, 65535)
    # Compared with each device's free memory at every start: a string there fails them all.
    _check_whole(raw.get("required_mib", 0), where, "required_mib", 0)
    if "when_cpu_busy" in raw:
        raw = {**raw, "when_cpu_busy": _cpu_busy_override(raw["when_cpu_busy"], where)}
    spec = _build(ModelSpec, raw, where)
    return dataclasses.replace(spec, options=dict(spec.options))


def _managed(raw: Any) -> ManagedConfig:
    """The ``[managed]`` table, every key checked: it is written by ``init``, so anything else
    in it is a hand edit gone wrong."""
    if not isinstance(raw, dict):
        raise ConfigError(f"[managed]: must be a table, not {raw!r}")
    managed = _build(ManagedConfig, {"mode": "", **raw}, "managed")
    if managed.mode not in MODES:
        raise ConfigError(f"[managed]: mode must be one of {MODES}, not {managed.mode!r}")
    if not isinstance(managed.text, str):
        raise ConfigError(f"[managed]: text must be a model id or \"\", not {managed.text!r}")
    stt = managed.stt
    if not isinstance(stt, (list, tuple)) or not all(isinstance(i, str) and i for i in stt):
        raise ConfigError(f"[managed]: stt must be a list of model ids, not {stt!r}")
    if not isinstance(managed.shared, bool):
        raise ConfigError(f"[managed]: shared must be true or false, not {managed.shared!r}")
    if not isinstance(managed.llamacpp_binary, str):
        raise ConfigError("[managed]: llamacpp_binary must be the path to a llama-server, not "
                          f"{managed.llamacpp_binary!r}")
    return dataclasses.replace(managed, stt=tuple(stt))


def _cpu_busy_override(raw: Any, where: str) -> CpuBusyOverride:
    """A ``[models.when_cpu_busy]`` table. Its options are checked by the model's engine, as the
    model's own are."""
    where = f"{where} when_cpu_busy"
    if not isinstance(raw, dict):
        raise ConfigError(f"{where}: must be a table, not {raw!r}")
    override = _build(CpuBusyOverride, raw, where)
    if override.required_mib is not None:
        _check_whole(override.required_mib, where, "required_mib", 0)
    if not isinstance(override.options, dict):
        raise ConfigError(f"{where}: options must be a table, not {override.options!r}")
    return dataclasses.replace(override, options=dict(override.options))
