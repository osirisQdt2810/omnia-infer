"""``[context."<model id>"]`` and ``[replicas."<model id>"]``: one text model's context, and how
many replicas of one model may run at once.

Holds: ``ContextSettings``, ``ContextStore``, ``ReplicaStore``.
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path
from typing import Mapping, Optional

from omnia_infer.core.errors import ConfigError
from omnia_infer.core.home.tables.document import (
    CTX_SIZE_ENV,
    KV_CACHE_TYPES,
    TomlTable,
    _whole,
)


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

    def named(self) -> tuple[str, ...]:
        """The keys this sets, in table order."""
        return tuple(f.name for f in dataclasses.fields(self) if getattr(self, f.name))

    def without(self, keys: tuple[str, ...]) -> "ContextSettings":
        """These settings with each of ``keys`` back to the catalog's own (0 or "")."""
        return dataclasses.replace(self, **{key: type(getattr(self, key))() for key in keys})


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

    def source(self, model_id: str, key: str) -> str:
        """Where ``model_id``'s ``key`` comes from: its table, ``OMNIA_INFER_CTX_SIZE`` (a
        ``ctx_size`` its table leaves out), or "" when nothing sets it."""
        raw = self._table.read().get(model_id, {})
        if isinstance(raw, dict) and key in raw:
            return f'[context."{model_id}"]'
        if key == "ctx_size" and self._environ.get(CTX_SIZE_ENV, "").strip():
            return CTX_SIZE_ENV
        return ""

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
