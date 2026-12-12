"""``[devices]``, ``[queue]`` and ``[logging]``: what the machine's devices, a request's wait for
its model, and the gateway's log lines are, one store each.

Holds: ``DevicesStore``, ``QueueStore``, ``LoggingStore``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping, Optional

from omnia_infer.core.errors import ConfigError
from omnia_infer.core.home.tables.document import (
    LOG_FORMAT_ENV,
    LOG_FORMATS,
    MAX_GPUS_ENV,
    MAX_OFFLOAD_ENV,
    TomlTable,
)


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
