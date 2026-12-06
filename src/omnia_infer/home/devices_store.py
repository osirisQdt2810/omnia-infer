"""``DevicesStore``: ``[devices]`` in ``config.toml`` — ``operator_binaries`` and the probe
settings a home's own ``init``/migration writes, read back into its ``Environment`` at every
``serve`` (§2.4's ``operator_binaries``)."""

from __future__ import annotations

from pathlib import Path

from omnia_infer.home.toml_table import TomlTable


class DevicesStore:
    def __init__(self, config_file: Path) -> None:
        self._table = TomlTable(config_file, "devices")

    def read(self) -> dict:
        return self._table.read()

    def operator_binaries(self) -> dict[str, str]:
        raw = self.read().get("operator_binaries", {})
        return {str(k): str(v) for k, v in raw.items()} if isinstance(raw, dict) else {}

    def set_operator_binary(self, engine: str, path: str) -> None:
        """Record ``path`` as the operator's own binary for ``engine`` (``init
        --llamacpp-binary``, or a migration adopting one already on disk)."""
        table = self.read()
        binaries = dict(table.get("operator_binaries", {}))
        binaries[engine] = path
        table["operator_binaries"] = binaries
        self._table.write(table)
