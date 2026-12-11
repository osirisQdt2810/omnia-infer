"""``[tenants]`` in ``config.toml``: who shares the server, and on what terms (D22).

A tenant is a group of tokens: a token's own ``tenant`` field, else its name. ``[tenants]``
holds every tenant's defaults and ``[tenants."<name>"]`` one tenant's own keys, laid over them
key by key (like ``[routing]``). The table being there at ``serve``'s start turns tenancy on;
an empty one turns it on with no limits (fair ordering and per-tenant metrics only).

Holds: ``PRIORITIES``, ``TenantPolicy``, ``TenancySettings`` and ``TenantStore``.
"""

from __future__ import annotations

import dataclasses
import math
import re
from pathlib import Path
from typing import Any, ClassVar, Mapping, Optional

from omnia_infer.core.errors import ConfigError
from omnia_infer.core.home.tables import TomlTable

#: The priority classes, highest first: a class is served only while no higher one waits.
PRIORITIES = ("high", "normal", "low")
#: What a tenant may be called: it is a metric label and a TOML key.
_NAME = re.compile(r"[A-Za-z0-9._-]{1,64}")
_MAX_WEIGHT = 1000.0
_LIMITS = ("requests_per_minute", "tokens_per_minute", "tokens_per_day", "concurrent")


@dataclasses.dataclass(frozen=True)
class TenantPolicy:
    """One tenant's terms; a limit of 0 is no limit."""

    #: Its share of a full waiting room against the other tenants of its class, (0, 1000].
    weight: float = 1.0
    #: One of :data:`PRIORITIES`.
    priority: str = "normal"
    requests_per_minute: int = 0
    tokens_per_minute: int = 0
    #: Tokens per UTC day.
    tokens_per_day: int = 0
    #: Requests in flight at once (admitted, not yet ended).
    concurrent: int = 0
    #: ``fnmatch`` globs over model ids it may use; () is every model.
    models: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class TenancySettings:
    """Every tenant's terms: the defaults, and each named tenant's (the defaults with its own
    keys laid over them). ``raw`` is what the operator wrote for each named tenant."""

    defaults: TenantPolicy
    tenants: Mapping[str, TenantPolicy] = dataclasses.field(default_factory=dict)
    raw: Mapping[str, Mapping[str, Any]] = dataclasses.field(default_factory=dict)

    def policy(self, tenant: str) -> TenantPolicy:
        """``tenant``'s terms; a tenant with no table of its own has the defaults."""
        return self.tenants.get(tenant, self.defaults)


class TenantStore:
    """``[tenants]`` and its ``[tenants."<name>"]`` tables; :meth:`put` and :meth:`remove`
    rewrite the whole family (comments inside it are not kept)."""

    KEYS: ClassVar[tuple[str, ...]] = ("weight", "priority", *_LIMITS, "models")

    def __init__(self, config_file: Path) -> None:
        self._table = TomlTable(config_file, "tenants")

    def settings(self) -> Optional[TenancySettings]:
        """Every tenant's terms; None when there is no ``[tenants]`` table (tenancy off).

        Raises:
            ConfigError: an unknown key, a weight that is not above 0 and at most 1000, a
                priority not in :data:`PRIORITIES`, a limit that is not a whole number of 0 or
                more, ``models`` not a list of names, or a tenant name outside
                ``[A-Za-z0-9._-]{1,64}``.
        """
        if not self._table.present():
            return None
        return self._settings_of(self._table.read())

    def check(self) -> None:
        """``[tenants]`` read once (``serve``'s start).

        Raises:
            ConfigError: as :meth:`settings`.
        """
        self.settings()

    def put(self, name: str, fields: Mapping[str, Any]) -> TenancySettings:
        """Make ``fields`` tenant ``name``'s own table (replacing any it had), then write the
        family; nothing is written when they cannot be used.

        Raises:
            ConfigError: as :meth:`settings`, for ``name`` or ``fields``.
        """
        table = self._table.read()
        defaults, tenants = self._split(table)
        tenants[name] = dict(fields)
        settings = self._settings_of({**defaults, **tenants})
        self._table.write(defaults, subtables=tenants)
        return settings

    def remove(self, name: str) -> Optional[TenancySettings]:
        """Drop tenant ``name``'s own table; None when it has none (nothing written)."""
        defaults, tenants = self._split(self._table.read())
        if name not in tenants:
            return None
        del tenants[name]
        settings = self._settings_of({**defaults, **tenants})
        self._table.write(defaults, subtables=tenants)
        return settings

    def _split(self, table: Mapping[str, Any]) -> tuple[dict, dict]:
        """``(defaults, {name: its own table})``."""
        defaults = {k: v for k, v in table.items() if k in self.KEYS}
        tenants = {k: dict(v) if isinstance(v, dict) else v for k, v in table.items()
                   if k not in self.KEYS}
        return defaults, tenants

    def _settings_of(self, table: Mapping[str, Any]) -> TenancySettings:
        defaults_raw, tenants_raw = self._split(table)
        defaults_fields = self._fields(defaults_raw, "[tenants]")
        defaults = TenantPolicy(**defaults_fields)
        tenants, raw = {}, {}
        for name, own in tenants_raw.items():
            where = f'[tenants."{name}"]'
            if not _NAME.fullmatch(name):
                raise ConfigError(f"{where}: a tenant's name is 1 to 64 letters, digits and "
                                  "'._-'")
            if not isinstance(own, dict):
                raise ConfigError(f"{where} must be a table of {', '.join(self.KEYS)}, not "
                                  f"{own!r} ([tenants]' own keys are {', '.join(self.KEYS)}; "
                                  "any other names a tenant)")
            tenants[name] = TenantPolicy(**{**defaults_fields, **self._fields(own, where)})
            raw[name] = dict(own)
        return TenancySettings(defaults, tenants, raw)

    def _fields(self, raw: Mapping[str, Any], where: str) -> dict[str, Any]:
        """``raw``'s keys, checked, as :class:`TenantPolicy` arguments."""
        unknown = set(raw) - set(self.KEYS)
        if unknown:
            raise ConfigError(f"{where}: unknown key(s) {', '.join(sorted(unknown))}; known: "
                              f"{', '.join(self.KEYS)}")
        fields: dict[str, Any] = {}
        if "weight" in raw:
            weight = raw["weight"]
            if isinstance(weight, bool) or not isinstance(weight, (int, float)) \
                    or not math.isfinite(weight) or not 0 < weight <= _MAX_WEIGHT:
                raise ConfigError(f"{where} weight must be a number above 0 and at most "
                                  f"{_MAX_WEIGHT:g}, not {weight!r}")
            fields["weight"] = float(weight)
        if "priority" in raw:
            if raw["priority"] not in PRIORITIES:
                raise ConfigError(f"{where} priority must be one of {', '.join(PRIORITIES)}, "
                                  f"not {raw['priority']!r}")
            fields["priority"] = raw["priority"]
        for key in _LIMITS:
            if key in raw:
                value = raw[key]
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ConfigError(f"{where} {key} must be a whole number of 0 or more (0: "
                                      f"no limit), not {value!r}")
                fields[key] = value
        if "models" in raw:
            models = raw["models"]
            if not isinstance(models, list) or not all(isinstance(m, str) and m
                                                       for m in models):
                raise ConfigError(f"{where} models must be a list of model ids or globs, not "
                                  f"{models!r}")
            fields["models"] = tuple(models)
        return fields
