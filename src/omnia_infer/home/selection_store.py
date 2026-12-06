"""``SelectionStore``: ``[selection]`` in ``config.toml`` — what is chosen, as the catalog and
the gateway see it (§2.5, §2.9), surviving a restart."""

from __future__ import annotations

from pathlib import Path

from omnia_infer.home.toml_table import TomlTable


class SelectionStore:
    def __init__(self, config_file: Path) -> None:
        self._table = TomlTable(config_file, "selection")

    @property
    def config_file(self) -> Path:
        return self._table.config_file

    def read(self) -> dict:
        return self._table.read()

    def write(self, table: dict) -> None:
        """Replace ``[selection]`` in ``config.toml``, keeping every other section untouched (a
        hand-written ``[server]``/``[devices]``/``[[models]]`` is read, never rewritten)."""
        self._table.write(table)
