"""The home's ``config.toml`` tables, each read and written whole.

    TomlTable       read/replace ONE top-level ``[name]`` table (with ``subtables``, the whole
                    ``[name."<key>"]`` family), every other section untouched — the one
                    hand-rolled TOML writer every store here shares
    DevicesStore    ``[devices]``: ``operator_binaries``, ``exclusive``, ``max_gpus``,
                    ``max_offload`` and the probe settings (§2.4)
    QueueStore      ``[queue]``: ``load_wait_seconds``
    LoggingStore    ``[logging]``: ``format``, ``text`` or ``json``, ``OMNIA_INFER_LOG_FORMAT``
                    ahead of it (read by ``serve`` alone)
    ContextStore    ``[context."<model id>"]``: a text model's ``ctx_size``, ``parallel`` and
                    ``kv_cache_type`` (``ContextSettings``), ``ctx_size`` defaulting to
                    ``OMNIA_INFER_CTX_SIZE``
    ReplicaStore    ``[replicas."<model id>"]``: ``max``, how many replicas of one model may run
                    at once (1 unless set)
    RoutingStore    ``[routing]`` and ``[routing."<model id>"]``: how requests are spread over a
                    model's replicas (``RoutingSettings``: ``filters``, ``scorers``, ``picker``,
                    ``saturation``, ``saturation_waiting``); read only where ``max`` is above 1
    NodesStore      ``[nodes]``: where other machines' agents dial, its TLS, and their lease
                    (``NodeSettings``); absent, the gateway has no remote nodes
    GatewayStore    ``[gateway]``: ``workers``, the gateway worker processes (``GatewaySettings``;
                    1, this one process, unless set; ``serve --workers`` wins)

A ``[selection]`` table a 0.7 home still has is never read (0.8 serves every installed model).
"""

from __future__ import annotations

import dataclasses
import ipaddress
import math
import os
import re
from pathlib import Path
from typing import Any, ClassVar, Mapping, Optional

from omnia_infer.core.errors import ConfigError

try:  # stdlib from 3.11
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - depends on the interpreter
    import tomli as tomllib  # type: ignore[no-redef]

#: How many GPUs the server may hold at once, ahead of ``[devices] max_gpus``.
MAX_GPUS_ENV = "OMNIA_INFER_MAX_GPUS"
#: The largest share of a model's weights kept in system RAM, ahead of ``[devices]
#: max_offload``.
MAX_OFFLOAD_ENV = "OMNIA_INFER_MAX_OFFLOAD"
#: Every text model's ``ctx_size``, unless its own ``[context."<model id>"]`` names one.
CTX_SIZE_ENV = "OMNIA_INFER_CTX_SIZE"
#: The gateway's log format, ahead of ``[logging] format``.
LOG_FORMAT_ENV = "OMNIA_INFER_LOG_FORMAT"
#: The KV cache types a ``[context."<model id>"] kv_cache_type`` may name (llama.cpp's own).
KV_CACHE_TYPES = ("f16", "q8_0", "q4_0")
#: The formats ``[logging] format`` may name (``LogSetup``'s own; kept here so the config store
#: imports nothing of the telemetry package).
LOG_FORMATS = ("text", "json")
#: What a saturated pool does (``[routing] saturation``): nothing; count and log it; or refuse
#: the request with 429.
SATURATION_MODES = ("off", "shadow", "enforce")
#: A section header line, ``[name]`` or ``[[name]]``, a trailing comment allowed: group 1 is the
#: bracketed header without its comment.
_HEADER = re.compile(r"\s*(\[\[?[^\]#]*\]\]?)\s*(?:#.*)?$")


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{key} = {_toml_value(v)}" for key, v in value.items()) + "}"
    raise TypeError(f"cannot write {value!r} as TOML")


def _dump_table(name: str, table: dict) -> str:
    """One ``[name]`` section: scalars and inline tables/arrays only."""
    lines = [f"[{name}]"]
    for key, value in table.items():
        lines.append(f"{key} = {_toml_value(value)}")
    return "\n".join(lines) + "\n"


class TomlTable:
    """``[name]`` inside one ``config.toml`` — read as a dict, or replaced whole."""

    def __init__(self, config_file: Path, name: str) -> None:
        self.config_file = config_file
        self.name = name

    def read(self) -> dict:
        if not self.config_file.is_file():
            return {}
        data = tomllib.loads(self.config_file.read_text(encoding="utf-8"))
        return data.get(self.name, {})

    def present(self) -> bool:
        """Whether ``config.toml`` has a ``[name]`` table at all (an empty one included)."""
        if not self.config_file.is_file():
            return False
        return self.name in tomllib.loads(self.config_file.read_text(encoding="utf-8"))

    def write(self, table: dict, *, subtables: Optional[Mapping[str, dict]] = None) -> None:
        """Replace ``[name]`` in ``config.toml``, keeping every other section untouched (a
        hand-written ``[server]``/``[[models]]`` is read, never rewritten). With ``subtables``
        the whole family is replaced: ``[name]``, then one ``[name."<key>"]`` section per
        entry, and any ``[name.<key>]`` or ``[name."<key>"]`` section there was is dropped."""
        existing_text = ""
        if self.config_file.is_file():
            existing_text = self.config_file.read_text(encoding="utf-8")
        kept = self._without_section(existing_text, family=subtables is not None)
        sections = [_dump_table(self.name, table)]
        sections += [_dump_table(f'{self.name}."{key}"', sub)
                     for key, sub in (subtables or {}).items()]
        new_text = kept + ("\n" if kept and not kept.endswith("\n\n") else "") + \
            "\n".join(sections)
        self.config_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.config_file.with_suffix(".tmp")
        tmp.write_text(new_text, encoding="utf-8")
        os.replace(tmp, self.config_file)

    def _without_section(self, text: str, *, family: bool = False) -> str:
        """``text`` with its ``[name]`` section (and only that one; with ``family`` its
        ``[name.*]`` sections too) removed, line by line: simple and exact, since this store is
        the only writer of that section."""
        kept: list[str] = []
        skipping = False
        for line in text.splitlines():
            header = _HEADER.match(line)
            if header is not None:
                name = header.group(1)
                skipping = name == f"[{self.name}]" or (
                    family and name.startswith(f"[{self.name}."))
                if skipping:
                    continue
            if not skipping:
                kept.append(line)
        return "\n".join(kept).rstrip("\n")


class DevicesStore:
    """``[devices]`` in ``config.toml`` — ``operator_binaries`` and the probe settings a home's
    own ``init`` writes, read back into its ``Environment`` at every ``serve``."""

    def __init__(self, config_file: Path, environ: Optional[Mapping[str, str]] = None) -> None:
        self._table = TomlTable(config_file, "devices")
        self._environ = os.environ if environ is None else environ

    def read(self) -> dict:
        return self._table.read()

    def max_gpus(self) -> int:
        """How many GPUs the server holds at once: ``OMNIA_INFER_MAX_GPUS``, else ``[devices]
        max_gpus``, else 1. Models are packed onto those while their memory fits.

        Raises:
            ConfigError: it is not a whole number of 1 or more.
        """
        raw = self._setting(MAX_GPUS_ENV, "max_gpus", 1)
        try:
            value = int(raw) if not isinstance(raw, bool) else 0
        except (TypeError, ValueError):
            value = 0
        if value < 1 or (isinstance(raw, float) and raw != value):
            raise ConfigError(f"max_gpus ({MAX_GPUS_ENV} or [devices] max_gpus) must be a "
                              f"whole number of 1 or more, not {raw!r}")
        return value

    def max_offload(self) -> float:
        """The largest share (0..1) of a model's weights placement may keep in system RAM to
        seat it on a GPU a little too small: ``OMNIA_INFER_MAX_OFFLOAD``, else ``[devices]
        max_offload``, else 0.25. 0 never offloads.

        Raises:
            ConfigError: it is not a number from 0 to 1.
        """
        raw = self._setting(MAX_OFFLOAD_ENV, "max_offload", 0.25)
        try:
            value = float(raw) if not isinstance(raw, bool) else -1.0
        except (TypeError, ValueError):
            value = -1.0
        if not 0.0 <= value <= 1.0:
            raise ConfigError(f"max_offload ({MAX_OFFLOAD_ENV} or [devices] max_offload) must "
                              f"be a number from 0 to 1, not {raw!r}")
        return value

    def _setting(self, env_var: str, key: str, default: Any) -> Any:
        said = self._environ.get(env_var, "").strip()
        return said if said else self.read().get(key, default)

    def operator_binaries(self) -> dict[str, str]:
        raw = self.read().get("operator_binaries", {})
        return {str(k): str(v) for k, v in raw.items()} if isinstance(raw, dict) else {}

    def exclusive(self) -> bool:
        """``[devices] exclusive``: a model computes only on a GPU no other OS user runs a
        process on. True unless the operator wrote ``false``.

        Raises:
            ConfigError: it is not ``true`` or ``false``.
        """
        value = self.read().get("exclusive", True)
        if not isinstance(value, bool):
            raise ConfigError(f"[devices] exclusive must be true or false, not {value!r}")
        return value

    def set_operator_binary(self, engine: str, path: str) -> None:
        """Record ``path`` as the operator's own binary for ``engine`` (``init
        --llamacpp-binary``)."""
        table = self.read()
        binaries = dict(table.get("operator_binaries", {}))
        binaries[engine] = path
        table["operator_binaries"] = binaries
        self._table.write(table)


class QueueStore:
    """``[queue]`` in ``config.toml``: how long a request waits for its model to load."""

    def __init__(self, config_file: Path) -> None:
        self._table = TomlTable(config_file, "queue")

    def load_wait_seconds(self) -> float:
        """Seconds a request waits for its model to load (room made for it included) before it
        is answered ``503 model_not_ready``; the load goes on. 300 unless written.

        Raises:
            ConfigError: it is not a number above 0.
        """
        raw = self._table.read().get("load_wait_seconds", 300.0)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or raw <= 0:
            raise ConfigError(f"[queue] load_wait_seconds must be a number above 0, not {raw!r}")
        return float(raw)


class LoggingStore:
    """``[logging]`` in ``config.toml``: the format of the gateway's own log lines."""

    def __init__(self, config_file: Path, environ: Optional[Mapping[str, str]] = None) -> None:
        self._table = TomlTable(config_file, "logging")
        self._environ = os.environ if environ is None else environ

    def format(self) -> str:
        """``OMNIA_INFER_LOG_FORMAT``, else ``[logging] format``, else ``text``.

        Raises:
            ConfigError: it is neither ``text`` nor ``json``.
        """
        said = self._environ.get(LOG_FORMAT_ENV, "").strip()
        raw = said if said else self._table.read().get("format", "text")
        if raw not in LOG_FORMATS:
            raise ConfigError(f"the log format ({LOG_FORMAT_ENV} or [logging] format) must be "
                              f"{' or '.join(LOG_FORMATS)}, not {raw!r}")
        return raw


@dataclasses.dataclass(frozen=True)
class ContextSettings:
    """What an operator set for one text model's context; 0 and "" leave the catalog's own."""

    #: Tokens the whole server process holds, shared out over its ``parallel`` slots.
    ctx_size: int = 0
    #: Requests served at once, each in its own slot (llama.cpp's ``-np``).
    parallel: int = 0
    #: How the KV cache is stored: one of :data:`KV_CACHE_TYPES`.
    kv_cache_type: str = ""

    def __bool__(self) -> bool:
        return bool(self.ctx_size or self.parallel or self.kv_cache_type)


class ContextStore:
    """``[context."<model id>"]`` in ``config.toml``: one table per text model, read again each
    time a model's pool is built. ``OMNIA_INFER_CTX_SIZE`` is every model's ``ctx_size`` where
    its own table names none."""

    _KEYS = ("ctx_size", "parallel", "kv_cache_type")

    def __init__(self, config_file: Path, environ: Optional[Mapping[str, str]] = None) -> None:
        self._table = TomlTable(config_file, "context")
        self._environ = os.environ if environ is None else environ

    def model_ids(self) -> list[str]:
        """The model ids the operator wrote a table for."""
        return list(self._table.read())

    def settings(self, model_id: str) -> ContextSettings:
        """``model_id``'s settings; empty where neither its table nor the environment says.

        Raises:
            ConfigError: its table, or ``OMNIA_INFER_CTX_SIZE``, holds what cannot be run.
        """
        raw = self._table.read().get(model_id, {})
        where = f'[context."{model_id}"]'
        if not isinstance(raw, dict):
            raise ConfigError(f"{where} must be a table of {', '.join(self._KEYS)}, not {raw!r}")
        unknown = set(raw) - set(self._KEYS)
        if unknown:
            raise ConfigError(f"{where}: unknown key(s) {', '.join(sorted(unknown))}; known: "
                              f"{', '.join(self._KEYS)}")
        ctx_size = (_whole(raw["ctx_size"], f"{where} ctx_size") if "ctx_size" in raw
                    else self._env_ctx_size())
        parallel = _whole(raw["parallel"], f"{where} parallel") if "parallel" in raw else 0
        kv_cache_type = raw.get("kv_cache_type", "")
        if "kv_cache_type" in raw and kv_cache_type not in KV_CACHE_TYPES:
            raise ConfigError(f"{where} kv_cache_type must be one of "
                              f"{', '.join(KV_CACHE_TYPES)}, not {kv_cache_type!r}")
        return ContextSettings(ctx_size, parallel, kv_cache_type)

    def check(self) -> None:
        """Every table, and the environment, read once.

        Raises:
            ConfigError: as :meth:`settings`, for the first that cannot be run.
        """
        self._env_ctx_size()
        for model_id in self.model_ids():
            self.settings(model_id)

    def _env_ctx_size(self) -> int:
        said = self._environ.get(CTX_SIZE_ENV, "").strip()
        if not said:
            return 0
        try:
            value = int(said)
        except ValueError:
            value = 0
        return _whole(value, CTX_SIZE_ENV, raw=said)


class ReplicaStore:
    """``[replicas."<model id>"]`` in ``config.toml``: how many replicas of one model may run
    at once, read again each time a model's pool is built."""

    _KEYS = ("max",)

    def __init__(self, config_file: Path) -> None:
        self._table = TomlTable(config_file, "replicas")

    def max_replicas(self, model_id: str) -> int:
        """``model_id``'s ``max``; 1 unless set.

        Raises:
            ConfigError: its entry is not a table, names an unknown key, or ``max`` is not a
                whole number of 1 or more.
        """
        raw = self._table.read().get(model_id, {})
        where = f'[replicas."{model_id}"]'
        if not isinstance(raw, dict):
            raise ConfigError(f"{where} must be a table of {', '.join(self._KEYS)}, not {raw!r}")
        unknown = set(raw) - set(self._KEYS)
        if unknown:
            raise ConfigError(f"{where}: unknown key(s) {', '.join(sorted(unknown))}; known: "
                              f"{', '.join(self._KEYS)}")
        return _whole(raw["max"], f"{where} max") if "max" in raw else 1

    def check(self) -> None:
        """Every table, read once.

        Raises:
            ConfigError: as :meth:`max_replicas`, for the first that is wrong.
        """
        for model_id in self._table.read():
            self.max_replicas(model_id)


@dataclasses.dataclass(frozen=True)
class RoutingSettings:
    """How requests are spread over one model's replicas (``[routing]``, then
    ``[routing."<id>"]``); every name is a registered router plugin."""

    #: Filters, run in order; each drops candidates the request should not go to.
    filters: tuple[str, ...] = ("free_slot", "balanced")
    #: (scorer name, weight >= 0), in the order written; unnamed or weight 0 = not run.
    scorers: tuple[tuple[str, float], ...] = (("prefix", 2.0), ("session", 1.0), ("load", 1.0))
    #: What chooses among the scored candidates.
    picker: str = "max_score"
    #: One of :data:`SATURATION_MODES`.
    saturation: str = "shadow"
    #: Requests waiting for a slot on EVERY replica at which the pool is saturated.
    saturation_waiting: int = 8


class RoutingStore:
    """``[routing]`` in ``config.toml``: its profile fields are every model's defaults; any other
    key names a model and is a table of the same fields, laid over them key by key (``scorers``
    replaced whole). Read again each time a model's pool is built."""

    KEYS: ClassVar[tuple[str, ...]] = ("filters", "scorers", "picker", "saturation",
                                       "saturation_waiting")

    def __init__(self, config_file: Path) -> None:
        self._table = TomlTable(config_file, "routing")

    def model_ids(self) -> list[str]:
        """The model ids the operator wrote a table for: the keys that are not profile
        fields."""
        return [key for key in self._table.read() if key not in self.KEYS]

    def settings(self, model_id: str) -> RoutingSettings:
        """``model_id``'s settings: the defaults, then ``[routing]``'s fields, then its own
        table's (none for "").

        Raises:
            ConfigError: an unknown key, a model entry that is not a table, ``filters`` not a
                list of strings, a weight that is not a number of 0 or more, ``picker`` not a
                name, ``saturation`` not one of :data:`SATURATION_MODES`, or
                ``saturation_waiting`` not a whole number of 1 or more.
        """
        table = self._table.read()
        fields = self._fields({k: v for k, v in table.items() if k in self.KEYS}, "[routing]")
        if model_id and model_id not in self.KEYS:
            raw = table.get(model_id, {})
            where = f'[routing."{model_id}"]'
            if not isinstance(raw, dict):
                raise ConfigError(f"{where} must be a table of {', '.join(self.KEYS)}, not "
                                  f"{raw!r} ([routing]'s own keys are {', '.join(self.KEYS)}; "
                                  "any other names a model)")
            unknown = set(raw) - set(self.KEYS)
            if unknown:
                raise ConfigError(f"{where}: unknown key(s) {', '.join(sorted(unknown))}; "
                                  f"known: {', '.join(self.KEYS)}")
            fields.update(self._fields(raw, where))
        return RoutingSettings(**fields)

    def check(self) -> None:
        """``[routing]`` and every model's table, read once.

        Raises:
            ConfigError: as :meth:`settings`, for the first that is wrong.
        """
        self.settings("")
        for model_id in self.model_ids():
            self.settings(model_id)

    @staticmethod
    def _fields(raw: Mapping[str, Any], where: str) -> dict[str, Any]:
        """``raw``'s profile fields, checked, as :class:`RoutingSettings` arguments."""
        fields: dict[str, Any] = {}
        if "filters" in raw:
            filters = raw["filters"]
            if not isinstance(filters, list) or not all(isinstance(f, str) for f in filters):
                raise ConfigError(f"{where} filters must be a list of names, not {filters!r}")
            fields["filters"] = tuple(filters)
        if "scorers" in raw:
            scorers = raw["scorers"]
            if not isinstance(scorers, dict):
                raise ConfigError(f"{where} scorers must be a table of name = weight, not "
                                  f"{scorers!r}")
            for name, weight in scorers.items():
                if isinstance(weight, bool) or not isinstance(weight, (int, float)) \
                        or not weight >= 0:
                    raise ConfigError(f"{where} scorers.{name} must be a number of 0 or more, "
                                      f"not {weight!r}")
            fields["scorers"] = tuple((name, float(w)) for name, w in scorers.items())
        if "picker" in raw:
            picker = raw["picker"]
            if not isinstance(picker, str) or not picker:
                raise ConfigError(f"{where} picker must be a name, not {picker!r}")
            fields["picker"] = picker
        if "saturation" in raw:
            saturation = raw["saturation"]
            if saturation not in SATURATION_MODES:
                raise ConfigError(f"{where} saturation must be one of "
                                  f"{', '.join(SATURATION_MODES)}, not {saturation!r}")
            fields["saturation"] = saturation
        if "saturation_waiting" in raw:
            fields["saturation_waiting"] = _whole(raw["saturation_waiting"],
                                                  f"{where} saturation_waiting")
        return fields


@dataclasses.dataclass(frozen=True)
class NodeSettings:
    """``[nodes]``: the listener other machines' agents dial, its certificate, the CA their data
    ports are checked against ("" for the system's), the slices they may offer (none named:
    this machine's own) and their lease."""

    host: str
    port: int
    tls_cert: str = ""
    tls_key: str = ""
    ca: str = ""
    slices: tuple[str, ...] = ()
    lease_seconds: float = 5.0

    @property
    def loopback(self) -> bool:
        return self.host == "localhost" or _is_loopback(self.host)


def _is_loopback(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class NodesStore:
    """``[nodes]`` in ``config.toml``: whether, and how, other machines' agents join."""

    def __init__(self, config_file: Path) -> None:
        self._table = TomlTable(config_file, "nodes")

    def settings(self) -> Optional[NodeSettings]:
        """None when ``listen`` is absent or empty (no remote nodes).

        Raises:
            ConfigError: ``listen`` is not ``host:port``; a listener off loopback has no
                certificate and key; ``slices`` is not a list of names; ``lease_seconds`` is
                not a number above 1.
        """
        raw = self._table.read()
        listen = raw.get("listen", "")
        if not isinstance(listen, str):
            raise ConfigError(f"[nodes] listen must be a string, not {listen!r}")
        if not listen.strip():
            return None
        host, port = self._address(listen.strip())
        cert, key, ca = (self._text(raw, name) for name in ("tls_cert", "tls_key", "ca"))
        slices = raw.get("slices", [])
        if not isinstance(slices, list) or not all(isinstance(s, str) and s for s in slices):
            raise ConfigError(f"[nodes] slices must be a list of slice names, not {slices!r}")
        lease = raw.get("lease_seconds", 5.0)
        if isinstance(lease, bool) or not isinstance(lease, (int, float)) \
                or not math.isfinite(lease) or lease <= 1.0:
            raise ConfigError(f"[nodes] lease_seconds must be a number above 1, not {lease!r}")
        settings = NodeSettings(host, port, cert, key, ca, tuple(slices), float(lease))
        if not settings.loopback and not (cert and key):
            raise ConfigError(f"[nodes] listen = {listen!r} is off loopback: tls_cert and "
                              "tls_key are required")
        return settings

    @staticmethod
    def _address(listen: str) -> tuple[str, int]:
        host, sep, port = listen.rpartition(":")
        host = host[1:-1] if host.startswith("[") and host.endswith("]") else host
        if not sep or not host or not port.isdigit() or not 0 < int(port) < 65536:
            raise ConfigError(f"[nodes] listen must be host:port, not {listen!r}")
        return host, int(port)

    @staticmethod
    def _text(raw: Mapping[str, Any], name: str) -> str:
        value = raw.get(name, "")
        if not isinstance(value, str):
            raise ConfigError(f"[nodes] {name} must be a path, not {value!r}")
        return value


@dataclasses.dataclass(frozen=True)
class GatewaySettings:
    """``[gateway]``: how many gateway worker processes serve the public socket (1: this one
    process, as on a desktop)."""

    workers: int = 1


class GatewayStore:
    """``[gateway]`` in ``config.toml``, read at ``serve``'s start (``serve --workers`` wins)."""

    MAX_WORKERS: ClassVar[int] = 32

    def __init__(self, config_file: Path) -> None:
        self._table = TomlTable(config_file, "gateway")

    def settings(self) -> GatewaySettings:
        """Raises ConfigError: ``workers`` is not a whole number from 1 to 32."""
        workers = self._table.read().get("workers", 1)
        return GatewaySettings(self.workers(workers, "[gateway] workers"))

    @classmethod
    def workers(cls, value: Any, where: str) -> int:
        """``value`` as a worker count.

        Raises:
            ConfigError: it is not a whole number from 1 to :attr:`MAX_WORKERS`.
        """
        if isinstance(value, bool) or not isinstance(value, int) \
                or not 1 <= value <= cls.MAX_WORKERS:
            raise ConfigError(f"{where} must be a whole number from 1 to {cls.MAX_WORKERS}, "
                              f"not {value!r}")
        return value


def _whole(value: Any, where: str, raw: Any = None) -> int:
    """``value`` when it is a whole number of 1 or more (never a bool or a float).

    Raises:
        ConfigError: it is not; the message shows ``raw`` when given, else ``value``.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ConfigError(f"{where} must be a whole number of 1 or more, not "
                          f"{value if raw is None else raw!r}")
    return value
